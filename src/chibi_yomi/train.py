"""Training: pretraining on Wikipedia labelled by Haqumei, then fine-tuning on the synthetic data (modal/app.py has the
recipe).

The loss is the reading head's CTC plus the accent head's cross-entropy: falls and boundaries for each mora, and long
vowels for the ウ after an o and the イ after an e. Sentences with a reading only train the reading head alone. The
accent head gets the moras of the true reading.

Each evaluation writes last.pt (with the optimizer, so that a stopped run started again with the same --out continues
from it) and, when the score on the last --valid is the best so far, best.pt. The score is the reading's symbol error
rate plus a tenth of the share of sentences whose accent is not all right. ``checkpoint`` turns a kept state into a
checkpoint folder.

A data file may be followed by @ and shards, to use only those shards of it: wiki-14.npz@0,1,2.
"""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from . import config as C
from .data import Rows
from .model import BASE, NETWORK, ChibiYomi, ctc_greedy
from .text import BOUNDARIES, LAYOUT, MORAS, TOKENS


def source(text):
    path, _, shards = text.partition("@")
    return Path(path), ({int(s) for s in shards.split(",")} if shards else None)


def edit_distance(a, b):
    row = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        previous, row[0] = row[0], i
        for j, cb in enumerate(b, 1):
            previous, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, previous + (ca != cb))
    return row[-1]


def batches(rows, size, rng):
    """Batches of sentences of similar length: 100 batches' worth sorted by length at a time, then shuffled."""
    while True:
        order = rng.permutation(len(rows))
        out = []
        for s in range(0, len(order), size * 100):
            part = order[s:s + size * 100]
            part = part[np.argsort(rows.lengths[part] + rng.uniform(0, 3, len(part)))]
            out += [part[i:i + size] for i in range(0, len(part), size)]
        for k in rng.permutation(len(out)):
            yield out[k]


def accent_loss(fall, bound, long, f, b, lg, mmask, acc):
    use = mmask & acc[:, None]
    if not use.any():
        return fall.sum() * 0.0
    loss = F.cross_entropy(fall.float()[use], f[use]) + F.cross_entropy(bound.float()[use], b[use])
    candidates = use & (lg > 0)
    if candidates.any():
        loss = loss + F.cross_entropy(long.float()[candidates], lg[candidates] - 1)
    return loss
EVAL_SIZE = 2000


def starting_point(args):
    """-> (the network's config, the weights to start from or None, the run's saved state to continue or None)."""
    if (args.out / "last.pt").exists():
        resume = torch.load(args.out / "last.pt", map_location="cpu", weights_only=True)
        return resume["config"], resume["state"], resume
    if args.init is not None:
        saved = torch.load(args.init, map_location="cpu", weights_only=True)
        return saved["config"], saved["state"], None
    if args.chars is None:
        raise SystemExit("--chars is needed when not starting from --init")
    chars = json.loads(args.chars.read_text(encoding="utf-8"))
    return {**BASE, "chars": chars, "tokens": TOKENS, "moras": MORAS, "boundaries": BOUNDARIES}, None, None


def main(argv=None):
    ap = argparse.ArgumentParser(prog="chibi-yomi train", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", action="append", required=True, help="npz[@shards], more than once for more files")
    ap.add_argument("--valid", type=Path, action="append", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--commit", help="this repository's commit, where the code runs without its Git folder")
    ap.add_argument("--chars", type=Path, help="the character table (prepare vocab); not needed with --init")
    ap.add_argument("--init", type=Path, help="start from the last.pt of another run (fine-tuning)")
    for name, kind in (("--steps", int), ("--batch", int), ("--lr", float), ("--warmup", int), ("--eval-every", int)):
        ap.add_argument(name, type=kind, required=True)
    args = ap.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    commit = args.commit or C.commit()

    def log(message):
        print(message, flush=True)
        with open(args.out / "train.log", "a") as f:
            f.write(message + "\n")

    network, start, resume = starting_point(args)
    if network["tokens"] != TOKENS or network["moras"] != MORAS or network["boundaries"] != BOUNDARIES:
        raise SystemExit("the run has other token, mora or boundary tables than this version of chibi-yomi")
    chars = network["chars"]
    train = Rows([source(d) for d in args.data], chars)
    valids = {p.stem: Rows([(p, None)], chars) for p in args.valid}
    log(f"train {len(train)} sentences ({int(train.acc.sum())} with accent), valid "
        + ", ".join(f"{k} {len(v)}" for k, v in valids.items()))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(0)
    model = ChibiYomi.from_config(network)
    if start is not None:
        model.load_state_dict(start)
    model = model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    schedule = lambda s: min(1.0, (s + 1) / args.warmup) * 0.5 * (1 + math.cos(math.pi * min(s / args.steps, 1.0)))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, schedule)
    start_step, best = 0, float("inf")
    if resume is not None:
        optimizer.load_state_dict(resume["optimizer"])
        scheduler.load_state_dict(resume["scheduler"])
        start_step, best = resume["step"], resume["best"]
        log(f"continuing from step {start_step}")
    log(f"parameters {sum(p.numel() for p in model.parameters()):,}, "
        f"network { {k: network[k] for k in NETWORK} }"
        + (f", from {args.init}" if args.init is not None and resume is None else ""))
    autocast = torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda")

    def evaluate(rows):
        """-> the reading's symbol error rate and the share of sentences whose accent (on the true moras) is all right."""
        model.eval()
        errors = length = acc_rows = acc_exact = 0
        n = min(len(rows), EVAL_SIZE)
        with torch.no_grad(), autocast:
            for s in range(0, n, 128):
                x, mask, y, m, mmask, f, b, lg, acc = (t.to(device) if torch.is_tensor(t) else t
                                                       for t in rows.batch(list(range(s, min(s + 128, n)))))
                memory = model.encode(x, mask)
                log_probs, slots = model.read(memory, mask)
                for out, target in zip(ctc_greedy(log_probs.float(), slots, TOKENS), y):
                    truth = "".join(TOKENS[t] for t in target.tolist())
                    errors += edit_distance(out, truth)
                    length += len(truth)
                fall, bound, _ = model.accent(m, mmask, memory, mask)
                same = ((fall.argmax(-1) == f) & (bound.argmax(-1) == b)) | ~mmask
                acc_rows += int(acc.sum())
                acc_exact += int((same.all(1) & acc).sum())
        model.train()
        return {"read": errors / max(length, 1), "accent-exact": acc_exact / max(acc_rows, 1)}

    def save(name, step, **more):
        state = {"config": network, "state": model.state_dict(), "step": step, "commit": commit, **more}
        torch.save(state, args.out / f"{name}.tmp")
        (args.out / f"{name}.tmp").replace(args.out / name)        # never leave a half-written file

    rng = np.random.default_rng(start_step)
    stream = batches(train, args.batch, rng)
    key = list(valids)[-1]
    started, seen, total_ctc, total_accent, count = time.time(), 0, 0.0, 0.0, 0
    model.train()
    for step in range(start_step + 1, args.steps + 1):
        x, mask, y, m, mmask, f, b, lg, acc = train.batch(next(stream))
        x, mask, m, mmask, f, b, lg, acc = (t.to(device) for t in (x, mask, m, mmask, f, b, lg, acc))
        with autocast:
            memory = model.encode(x, mask)
            log_probs, slots = model.read(memory, mask)
            fall, bound, long = model.accent(m, mmask, memory, mask)
        ctc = F.ctc_loss(log_probs.float().transpose(0, 1), torch.cat(y).to(device), slots.sum(1),
                         torch.tensor([len(t) for t in y], device=device), blank=0, zero_infinity=True)
        accent = accent_loss(fall, bound, long, f, b, lg, mmask, acc)
        loss = ctc + accent
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        seen += len(y)
        total_ctc += ctc.item()
        total_accent += accent.item()
        count += 1
        if step % args.eval_every == 0 or step == args.steps:
            results = {k: evaluate(v) for k, v in valids.items()}
            elapsed = time.time() - started
            log(f"step {step} ctc {total_ctc / count:.4f} accent {total_accent / count:.4f} "
                + " ".join(f"{k} " + " ".join(f"{m} {v:.4f}" for m, v in r.items()) for k, r in results.items())
                + f" ({seen / len(train):.2f} passes, {seen / elapsed:.0f} sentences/s)")
            total_ctc = total_accent = 0.0
            count = 0
            r = results[key]
            score = r["read"] + 0.1 * (1 - r["accent-exact"])
            if score < best:
                best = score
                save("best.pt", step)
            save("last.pt", step, optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(), best=best)
    log(f"done: best {key} score {best:.4f}")


def checkpoint(state, out, name, version):
    """A kept training state (best.pt or last.pt) -> a checkpoint folder."""
    saved = torch.load(state, map_location="cpu", weights_only=True)
    config = {"format": C.FORMAT, "model": C.MODEL, "name": name, "version": version, "license": C.LICENSE,
              "source": {"repository": C.REPOSITORY, "commit": saved["commit"], "step": saved["step"]},
              "data": C.DATA, **saved["config"], "layout": LAYOUT}
    C.write(out, config, saved["state"])

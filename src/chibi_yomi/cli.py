"""The chibi-yomi command: read, prepare <step>, train, evaluate and checkpoint."""
import argparse
import json
import sys
from pathlib import Path


def cmd_read(args):
    from .infer import load
    reader = load(args.model)
    if args.dictionary:
        reader.set_dictionary(args.dictionary)
    for r in reader.read_batch(args.text):
        print(json.dumps({"tokens": r.tokens, "kana": r.kana, "long": r.long, "symbols": r.symbols, "pitch": r.pitch},
                         ensure_ascii=False))


def prepare_evalsets(args):
    from .prepare.evalsets import build
    print(build(args.out, args.jsut_label, args.jkyb, args.cv, args.ita, args.dataset, args.accepted))


def prepare_wikipedia(args):
    from .prepare import wikipedia as W
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    excluded = W.Excluded(Path(args.exclude).read_text(encoding="utf-8").splitlines())
    for k, f in enumerate(sorted(Path(args.source).glob("train-*.parquet"))):
        print(f.name, W.extract(f, out / f"part-{k:02d}.txt.gz", excluded), flush=True)
    print("sentences before and after removing repeats:", W.dedupe(sorted(out.glob("part-*.txt.gz"))))


def prepare_label(args):
    from . import data
    from .prepare import wikipedia as W
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    valid = []
    for part in sorted(Path(args.sentences).glob("part-*.txt.gz")):
        name = part.name.removesuffix(".txt.gz").replace("part-", "wiki-")
        counts, rows = W.label_part(part, out / f"{name}.npz", args.workers)
        valid += rows
        print(name, counts, flush=True)
    print("wiki-valid", data.save(out / "wiki-valid.npz", valid))


def prepare_synthetic(args):
    from .prepare.synthetic import write
    print(write(args.dataset, args.out, args.workers))


def prepare_vocab(args):
    from .prepare.vocab import vocab
    print(vocab(args.counted, args.all, args.out), "characters")


def prepare_english(args):
    from .prepare.english import build
    print(build(sorted(Path(args.sentences).glob("part-*.txt.gz")), args.dataset, args.out, args.workers))


def cmd_evaluate(args):
    from .evaluate import run
    from .infer import load
    readers = {}
    for spec in args.models:
        name, _, path = spec.rpartition("=")
        reader = readers[name or Path(path).name] = load(path)
        if args.dictionary:
            reader.set_dictionary(args.dictionary)
    text = "\n".join(run(args.sets, readers, args.haqumei))
    if args.out:
        Path(args.out).write_text(text + "\n", encoding="utf-8")
    print(text)


def cmd_checkpoint(args):
    from .train import checkpoint
    checkpoint(args.state, args.out, args.name, args.version)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["train"]:
        from .train import main as train
        return train(argv[1:])
    ap = argparse.ArgumentParser(prog="chibi-yomi")
    sub = ap.add_subparsers(dest="command", required=True)

    p = sub.add_parser("read", help="read sentences: the reading with its marks and layer 1")
    p.add_argument("model", help="a checkpoint folder")
    p.add_argument("text", nargs="+")
    p.add_argument("--dictionary", help="an English word dictionary")

    p = sub.add_parser("prepare", help="make the evaluation sets, the training data or the dictionary")
    steps = p.add_subparsers(dest="step", required=True)
    s = steps.add_parser("evalsets", help="gather the evaluation sets")
    s.add_argument("--jsut-label", required=True, help="a clone of github.com/sarulab-speech/jsut-label")
    s.add_argument("--jkyb", required=True, help="JKYB-Parakeet's common_kanji_source.jsonl")
    s.add_argument("--cv", required=True, help="common-voice-ja-accepted-spellings's 8.0/test.jsonl")
    s.add_argument("--ita", required=True, help="a folder with the ITA corpus's *_transcript_ruby_utf8.txt")
    s.add_argument("--dataset", required=True, help="the synthetic data (JSON Lines)")
    s.add_argument("--accepted", help="the accepted readings of the synthetic sentences' phrases (JSON Lines)")
    s.add_argument("--out", required=True)
    s = steps.add_parser("wikipedia", help="cut Wikipedia into sentences")
    s.add_argument("--source", required=True, help="the folder of wikimedia/wikipedia's 20231101.ja parquet files")
    s.add_argument("--exclude", required=True, help="exclude.txt of the evaluation sets")
    s.add_argument("--out", required=True)
    s = steps.add_parser("label", help="label the Wikipedia sentences with Haqumei")
    s.add_argument("--sentences", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--workers", type=int, default=8)
    s = steps.add_parser("synthetic", help="turn the synthetic data into training data")
    s.add_argument("--dataset", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--workers", type=int, default=8)
    s = steps.add_parser("vocab", help="make the character table")
    s.add_argument("--counted", nargs="+", required=True, help="data files whose characters must be seen 3 times")
    s.add_argument("--all", nargs="+", required=True, help="data files whose characters are all kept")
    s.add_argument("--out", required=True)
    s = steps.add_parser("english", help="make the English word dictionary")
    s.add_argument("--sentences", required=True, help="the folder of Wikipedia sentences")
    s.add_argument("--dataset", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--workers", type=int, default=8)

    sub.add_parser("train", help="train a model (chibi-yomi train --help)", add_help=False)

    p = sub.add_parser("evaluate", help="evaluate checkpoints side by side")
    p.add_argument("models", nargs="+", help="[name=]checkpoint folder")
    p.add_argument("--sets", required=True, help="the folder prepare evalsets wrote")
    p.add_argument("--dictionary", help="an English word dictionary for every model")
    p.add_argument("--haqumei", action="store_true", help="evaluate Haqumei too")
    p.add_argument("--out")

    p = sub.add_parser("checkpoint", help="write a kept training state as a checkpoint folder")
    p.add_argument("state", help="a run's best.pt or last.pt")
    p.add_argument("--name", required=True)
    p.add_argument("--version", required=True)
    p.add_argument("--out", required=True)

    args = ap.parse_args(argv)
    if args.command == "prepare":
        globals()[f"prepare_{args.step}"](args)
    else:
        globals()[f"cmd_{args.command}"](args)

"""The training data as train.py reads it. A data file (npz) holds, for each sentence:

* ``x``: its characters as Unicode code points, so that the data does not depend on the character table;
* ``y``: its kana as ids in text.TOKENS (the reading head's answer), ``m``: its moras as ids in text.MORAS;
* ``a``: for each mora, the accent head's answers in one byte: bit 0 the fall, bits 1-2 the boundary
  (text.BOUNDARIES), bits 3-4 the long vowel (0 not a candidate, 1 said as written, 2 said long);
* ``acc``: whether it has accent answers (1) or a reading only (0); ``shard``: 0-15 from its hash, to take part of a
  file.
"""
import hashlib

import numpy as np

from .text import MORAS, TOKENS, split_moras

K = 6
MAX_CHARS = 512
SHARDS = 16
VALID_EDGE = 2 ** 64 - 2 ** 64 // 10_000     # sentences hashed above this (1 in 10,000) are for validation
TOKEN_ID = {c: i for i, c in enumerate(TOKENS)}
MORA_ID = {m: i for i, m in enumerate(MORAS)}


def hashed(text):
    return int.from_bytes(hashlib.blake2b(text.encode(), digest_size=8).digest(), "little")


def fits(x, kana):
    """Whether CTC can put ``kana`` in the slots of ``x`` (a repeated kana needs a blank between) and the model's
    positions hold ``x``."""
    repeats = sum(a == b for a, b in zip(kana, kana[1:]))
    return len(x) <= MAX_CHARS and len(x) * K >= len(kana) + repeats


def pack(rows):
    """rows: (model input, kana, falls or None, bounds or None, long labels or None, shard or None) -> (arrays, kept).
    Sentences that do not fit are left out."""
    xs, ys, ms, accents, acc, shards = [], [], [], [], [], []
    for x, kana, falls, bounds, longs, shard in rows:
        if not kana or not fits(x, kana) or any(c not in TOKEN_ID for c in kana):
            continue
        moras = split_moras(kana)
        n = len(moras)
        xs.append(np.frombuffer(x.encode("utf-32-le"), dtype="<u4"))
        ys.append(np.array([TOKEN_ID[c] for c in kana], dtype=np.uint8))
        ms.append(np.array([MORA_ID.get(m, 1) for m in moras], dtype=np.uint8))
        f = falls if falls is not None else [0] * n
        b = bounds if bounds is not None else [0] * n
        lg = longs if longs is not None else [0] * n
        accents.append(np.array([fa | (bo << 1) | (lo << 3) for fa, bo, lo in zip(f, b, lg)], dtype=np.uint8))
        acc.append(falls is not None)
        shards.append(shard if shard is not None else 0)

    def offsets(arrays):
        return np.cumsum([0] + [len(a) for a in arrays]).astype(np.int64)

    def joined(arrays, dtype):
        return np.concatenate(arrays) if arrays else np.zeros(0, dtype=dtype)

    arrays = {"x": joined(xs, "<u4"), "x_off": offsets(xs), "y": joined(ys, np.uint8), "y_off": offsets(ys),
              "m": joined(ms, np.uint8), "m_off": offsets(ms), "a": joined(accents, np.uint8),
              "acc": np.array(acc, dtype=np.uint8), "shard": np.array(shards, dtype=np.uint8)}
    return arrays, len(xs)


def save(path, rows):
    arrays, kept = pack(rows)
    np.savez(path, **arrays)
    return kept


class Rows:
    """Sentences of several data files with characters as ids of a character table (<unk>, 1, for those not in it),
    ready to make batches. ``sources`` is a list of (path, shards or None)."""

    def __init__(self, sources, chars):
        lookup = np.ones(0x110000, dtype=np.uint16)
        for i, c in enumerate(chars):
            if len(c) == 1:
                lookup[ord(c)] = i
        x, y, m, a, acc = [], [], [], [], []
        xo, yo, mo = [np.zeros(1, np.int64)], [np.zeros(1, np.int64)], [np.zeros(1, np.int64)]
        base = {"x": 0, "y": 0, "m": 0}
        for path, shards in sources:
            d = np.load(path)
            keep = np.isin(d["shard"], list(shards)) if shards is not None else np.ones(len(d["acc"]), bool)
            rows = np.nonzero(keep)[0]
            for key, parts, offs in (("x", x, xo), ("y", y, yo), ("m", m, mo)):
                off, values = d[f"{key}_off"], d[key]
                if len(rows) < len(keep):
                    starts, ends = off[rows], off[rows + 1]
                    index = np.concatenate([np.arange(s, e) for s, e in zip(starts, ends)]) if len(rows) else \
                        np.zeros(0, np.int64)
                    values = values[index]
                    off = np.concatenate([[0], np.cumsum(ends - starts)])
                if key == "x":
                    values = lookup[values]
                if key == "m":
                    a.append(d["a"][index] if len(rows) < len(keep) else d["a"])
                parts.append(values)
                offs.append(off[1:] + base[key])
                base[key] += int(off[-1])
            acc.append(d["acc"][rows])
        self.x, self.y, self.m, self.a = (np.concatenate(v) for v in (x, y, m, a))
        self.acc = np.concatenate(acc).astype(bool)
        self.xo, self.yo, self.mo = (np.concatenate(v) for v in (xo, yo, mo))
        self.lengths = np.diff(self.xo)

    def __len__(self):
        return len(self.lengths)

    def batch(self, indices):
        """-> chars (B, T), mask, kana targets (list), moras (B, U), mora mask, falls, bounds, longs, has-accent (B)."""
        import torch
        t = -(-int(max(self.lengths[i] for i in indices)) // 8) * 8      # lengths rounded up to 8: fewer shapes
        u = -(-int(max(self.mo[i + 1] - self.mo[i] for i in indices)) // 8) * 8
        n = len(indices)
        x = torch.zeros(n, t, dtype=torch.long)
        mask = torch.zeros(n, t, dtype=torch.bool)
        m = torch.zeros(n, u, dtype=torch.long)
        mmask = torch.zeros(n, u, dtype=torch.bool)
        a = torch.zeros(n, u, dtype=torch.long)
        y = []
        for row, i in enumerate(indices):
            chars = self.x[self.xo[i]:self.xo[i + 1]]
            x[row, :len(chars)] = torch.from_numpy(chars.astype(np.int64))
            mask[row, :len(chars)] = True
            s, e = self.mo[i], self.mo[i + 1]
            m[row, :e - s] = torch.from_numpy(self.m[s:e].astype(np.int64))
            mmask[row, :e - s] = True
            a[row, :e - s] = torch.from_numpy(self.a[s:e].astype(np.int64))
            y.append(torch.from_numpy(self.y[self.yo[i]:self.yo[i + 1]].astype(np.int64)))
        acc = torch.from_numpy(self.acc[list(indices)])
        return x, mask, y, m, mmask, a & 1, (a >> 1) & 3, (a >> 3) & 3, acc

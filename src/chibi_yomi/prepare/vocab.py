"""The character table, from the training data."""
import json
from pathlib import Path

import numpy as np


def vocab(counted, every, out, min_count=3):
    """The character table: <pad>, <unk>, then the characters seen ``min_count`` times or more in the data files
    ``counted`` and every character of the files ``every``. -> its size."""
    counts = np.zeros(0x110000, dtype=np.int64)
    for path in counted:
        counts += np.bincount(np.load(path)["x"], minlength=0x110000)
    keep = set(np.nonzero(counts >= min_count)[0].tolist())
    for path in every:
        keep |= set(np.unique(np.load(path)["x"]).tolist())
    chars = ["<pad>", "<unk>"] + sorted(chr(c) for c in keep)
    Path(out).write_text(json.dumps(chars, ensure_ascii=False), encoding="utf-8")
    return len(chars)

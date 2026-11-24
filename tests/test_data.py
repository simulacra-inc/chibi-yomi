import numpy as np

from chibi_yomi import data
from chibi_yomi.data import Rows
from chibi_yomi.text import MORAS, TOKENS

ROWS = [
    ("今日はいい天気", "キョウワイイテンキ", [1, 0, 0, 1, 0, 1, 0, 0], [0, 0, 1, 0, 1, 0, 0, 0], [0, 1, 0, 0, 0, 0, 0, 0], 3),
    ("東京", "トウキョウ", None, None, None, 5),
    ("x", "アアアアアアアアアア", None, None, None, 0),              # ten kana do not fit one character's six slots
]
CHARS = ["<pad>", "<unk>"] + sorted(set("今日はいい天気東"))


def test_labels_come_back_from_a_batch(tmp_path):
    assert data.save(tmp_path / "d.npz", ROWS) == 2
    rows = Rows([(tmp_path / "d.npz", None)], CHARS)
    x, mask, y, m, mmask, f, b, lg, acc = rows.batch([0, 1])
    assert [CHARS[c] for c in x[0][mask[0]].tolist()] == list("今日はいい天気")
    assert [CHARS[c] for c in x[1][mask[1]].tolist()] == ["東", "<unk>"]
    assert "".join(TOKENS[t] for t in y[0].tolist()) == "キョウワイイテンキ"
    assert [MORAS[t] for t in m[1][mmask[1]].tolist()] == ["ト", "ウ", "キョ", "ウ"]
    assert f[0][:8].tolist() == ROWS[0][2] and b[0][:8].tolist() == ROWS[0][3] and lg[0][:8].tolist() == ROWS[0][4]
    assert acc.tolist() == [True, False]


def test_shards_choose_sentences(tmp_path):
    data.save(tmp_path / "d.npz", ROWS)
    rows = Rows([(tmp_path / "d.npz", {5})], CHARS)
    assert len(rows) == 1
    x, mask, *_ = rows.batch([0])
    assert [CHARS[c] for c in x[0][mask[0]].tolist()] == ["東", "<unk>"]
    assert np.array_equal(rows.mo, [0, 4])

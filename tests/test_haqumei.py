import pytest

from chibi_yomi.prepare.haqumei import accent_labels, label
from chibi_yomi.text import BOUNDARIES, assemble


@pytest.mark.parametrize("reading", [
    "キョ'ウワ/イ'イ/テ'ンキデスネ",
    "ワタシワ/ガッコウニ_イキマ'ス",
    "ハシ'/ワタ'ル",
    "ジェット'キ",
])
def test_the_accent_head_answers_give_the_reading_back(reading):
    kana, moras, falls, bounds = accent_labels(reading)
    assert assemble(moras, falls, bounds, BOUNDARIES) == reading
    assert "".join(moras) == kana


def test_a_mark_inside_a_mora_has_no_answer():
    assert accent_labels("キ'ョウ") is None


def test_haqumei_labels_the_reading_the_accent_and_the_long_vowels():
    text, kana, falls, bounds, longs = label("東京へ行こう。")
    assert kana == "トウキョウエイコウ"
    assert sum(falls) >= 1 and bounds[-1] == 0
    assert longs[1] == 2 and longs[3] == 2          # トウキョウ is said トーキョー

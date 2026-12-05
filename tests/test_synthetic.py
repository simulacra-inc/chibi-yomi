import json
import random

import pytest

from chibi_yomi.prepare.synthetic import case_variant, label_reading, label_ok, write


def test_a_good_label_passes_and_gives_its_reading():
    text, label = "今日はいい天気ですね。", "今日は{キョ'ウワ}/いい{イ'イ}/天気ですね{テ'ンキデスネ}。"
    assert label_ok(text, label)
    assert label_reading(label) == "キョ'ウワ/イ'イ/テ'ンキデスネ"


@pytest.mark.parametrize("label", [
    "今日は{キョ'ウ'ワ}/いい{イ'イ}/天気ですね{テ'ンキデスネ}。",    # two falls in one phrase
    "今日は{キョ'ウガ}/いい{イ'イ}/天気ですね{テ'ンキデスネ}。",     # the written は does not match ガ
    "今日は{キョ'ウワ}いい{イ'イ}/天気ですね{テ'ンキデスネ}。",      # no boundary between phrases
    "今日は{キョ'ウワ}/いい{イ'イ}/天気ですね{テ'ンキデスネ}/。",    # a boundary at the end
])
def test_a_broken_label_is_caught(label):
    assert not label_ok("今日はいい天気ですね。", label)


def test_a_reading_only_label_has_no_marks():
    text = "今日はいい天気ですね。"
    assert label_ok(text, "今日は{キョウワ}いい{イイ}天気ですね{テンキデスネ}。", "v3-yomi")
    assert not label_ok(text, "今日は{キョ'ウワ}いい{イイ}天気ですね{テンキデスネ}。", "v3-yomi")


def test_a_case_copy_changes_only_whole_words_of_one_case():
    changed = case_variant("pushとiPhoneとIT", random.Random(0))
    assert changed.lower().startswith("push") and changed[:4] != "push"
    assert changed.endswith("とiPhoneとIT")


def test_the_english_file_holds_the_training_sentences_with_two_latin_letters(tmp_path):
    rows = [("train", "変更をpushした。", "変更を{ヘンコウヲ}push{プッシュ}した{シタ}。"),
            ("train", "ITの話。", "IT{アイティー}の{ノ}話{ハナシ}。"),
            ("train", "A型の血。", "A型{エーガタ}の{ノ}血{チ}。"),
            ("train", "今日はいい天気ですね。", "今日は{キョウワ}いい{イイ}天気ですね{テンキデスネ}。"),
            ("valid", "ITの本。", "IT{アイティー}の{ノ}本{ホン}。")]
    path = tmp_path / "dataset.jsonl"
    path.write_text("".join(json.dumps({"split": s, "text": t, "label": l, "spec": "v3-yomi"}, ensure_ascii=False) + "\n"
                            for s, t, l in rows), encoding="utf-8")
    counts = write(path, tmp_path, workers=1)
    assert counts["synthetic-train"]["of"] == 5           # with the case copy of push
    assert counts["synthetic-english"]["of"] == 3         # push, its case copy and IT
    assert counts["synthetic-valid"]["of"] == 1

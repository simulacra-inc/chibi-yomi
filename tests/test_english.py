import gzip
import json

from chibi_yomi.prepare.english import CHECKED, count, llm_readings
from chibi_yomi.text import load_dictionary


def write_labels(path, labels):
    path.write_text("".join(json.dumps({"split": "train", "label": label}, ensure_ascii=False) + "\n"
                            for label in labels), encoding="utf-8")
    return path


def test_a_word_is_read_only_where_written_kana_pin_its_reading_down(tmp_path):
    path = write_labels(tmp_path / "dataset.jsonl", [
        "mailを{メールヲ}",
        "e—mailを{イーメールヲ}",                        # gave mail ーメール
        "/C. difficileなどの{シーディフィシルナドノ}",     # gave difficile ーディフィシル
        "/Gmail、{ジーメール}",                          # gave gmail ジ
        "/Gmailで{ジーメールデ}",
    ])
    assert llm_readings(path) == {"mail": {"メール": 1}, "gmail": {"ジーメール": 1}}


def test_a_run_of_ascii_letters_beside_another_latin_letter_is_not_a_word(tmp_path):
    part = tmp_path / "part-00.txt.gz"
    with gzip.open(part, "wt", encoding="utf-8") as f:
        f.write("Hergéの作品。Zürichに住む。\nCampとcampとNHK。\n")
    total, upper = count(part)
    assert total == {"camp": 2, "nhk": 1}
    assert upper == {"camp": 0, "nhk": 1}


def test_every_checked_reading_is_one_layer1_can_read():
    assert load_dictionary(CHECKED)

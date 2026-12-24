import gzip
import json

import collections

from chibi_yomi.prepare.english import CHECKED, build, count, llm_readings, llm_runs, phrases
from chibi_yomi.words import load_dictionary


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
    total, upper, pieces = count(part)
    assert total == {"camp": 2, "nhk": 1}
    assert upper == {"camp": 0, "nhk": 1}
    assert pieces == {"herg": 1, "rich": 1}


def test_a_word_written_mostly_as_a_piece_of_a_longer_word_is_left_out(tmp_path):
    part = tmp_path / "part-00.txt.gz"
    with gzip.open(part, "wt", encoding="utf-8") as f:
        f.write("Jürgenが来た。Jürgenが言った。Campに行く。\n")
    path = write_labels(tmp_path / "dataset.jsonl", ["rgenの{アールジーイーエヌノ}", "campに{キャンプニ}"])
    build([part], path, tmp_path / "words.tsv", workers=1)
    words = load_dictionary(tmp_path / "words.tsv")
    assert "camp" in words and "rgen" not in words


def test_every_checked_reading_is_one_layer1_can_read():
    assert load_dictionary(CHECKED)


def test_a_phrase_is_kept_only_where_its_words_read_one_by_one_would_not_make_its_reading(tmp_path):
    path = write_labels(tmp_path / "dataset.jsonl", [
        "Thank youって{サンキューッテ}", "/Thank youと{サンキュート}", "/youが{ユーガ}",
        "Apple Watchを{アップルウォッチヲ}", "/Apple Watchで{アップルウォッチデ}",
        "See youと{シーユート}", "/See youって{シーユーッテ}",                # no word of it in the dictionary
        "Good jobと{グッジョブト}",                                            # seen once
        "Free Wi-Fiで{フリーワイファイデ}",                                    # not pinned down: Wi-Fi follows
    ])
    runs = llm_runs(path)
    assert runs["thank you"] == collections.Counter({"サンキュー": 2})
    assert "free wi" not in runs
    words = {"thank": "サンク", "apple": "アップル", "watch": "ウォッチ", "good": "グッド"}
    assert phrases(runs, words) == {"thank you": "サンキュー"}

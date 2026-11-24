import pytest

from chibi_yomi.text import (MORAS, TOKENS, WORDS, NothingToRead, layer1, load_dictionary, moras_of, split_moras,
                             substitute, write_dictionary)


def test_pitch_falls_after_the_marked_mora_and_boundaries_become_symbols():
    symbols, pitch = layer1("今日は、いい。", "キョ'ウワ_イ'イ", [False] * 5)
    assert symbols == ["<bos>", "ky", "o", "u", "w", "a", "_", "i", "i", "_", "<eos>"]
    assert pitch == [0, 3, 3, 1, 1, 1, 0, 3, 1, 0, 0]


def test_a_flat_phrase_stays_high_and_odaka_falls_after_its_last_mora():
    flat = layer1("ハシガ", "ハシガ", [False] * 3)
    odaka = layer1("ハシ/ワタル", "ハシ'/ワタル", [False] * 5)
    assert flat[1] == [0, 1, 1, 2, 2, 2, 2, 0]
    assert odaka[1][:6] == [0, 1, 1, 3, 3, 0]


def test_only_the_moras_the_model_lengthens_become_long_vowels():
    symbols = layer1("東京へ思う", "トウキョウエ/オモウ", [False, True, False, True, False, False, False, False])[0]
    assert symbols[1:9] == ["t", "o", "o", "ky", "o", "o", "e", "<sp>"]
    assert symbols[9:13] == ["o", "m", "o", "u"]


def test_the_end_of_the_sentence_comes_from_the_symbols_after_the_last_word():
    assert layer1("行く?", "イク", [False, False])[0][-2] == "?"
    assert layer1("行く!", "イク", [False, False])[0][-2] == "!"
    assert layer1("行く…", "イク", [False, False])[0][-2] == "_"
    assert layer1("行く", "イク", [False, False])[0][-2] == "u"


def test_layer1_refuses_a_reading_with_nothing_to_read_and_answers_that_do_not_fit():
    with pytest.raises(NothingToRead):
        layer1("。", "", [])
    with pytest.raises(ValueError):
        layer1("行く", "イク", [False])


def test_every_mora_of_a_reading_is_in_the_tables():
    kana = "キャッフェヴォーグヮンテュ"
    assert all(m in MORAS for m in split_moras(kana))
    assert all(c in TOKENS for c in kana)


def test_moras_of_rejects_what_is_not_kana():
    with pytest.raises(ValueError):
        moras_of("キョウa")


def test_english_words_are_replaced_whatever_their_case_and_only_as_whole_runs():
    words = {"push": "プッシュ", "python": "パイソン"}
    assert substitute("変更をpushしました", words) == "変更をプッシュしました"
    assert substitute("PUSHボタンとPython", words) == "プッシュボタンとパイソン"
    assert substitute("pushed", words) == "pushed"
    assert substitute("push1", words) == "プッシュ1"


def test_a_dictionary_file_comes_back_as_written(tmp_path):
    path = tmp_path / "words.tsv"
    write_dictionary(path, {"Review": "レビュー", "push": "プッシュ"})
    assert load_dictionary(path) == {"review": "レビュー", "push": "プッシュ"}


@pytest.mark.parametrize("body", [
    "word\treading\nreview\tレビュー\n",                         # the old header
    "chibi-yomi-words 1\nreview\n",                              # no reading
    "chibi-yomi-words 1\nreview\tレビュー\tllm\n",               # a third column
    "chibi-yomi-words 1\nit\tアイティー\n",                        # too short to be looked up
    "chibi-yomi-words 1\nreview\tれびゅー\n",                      # not katakana
    "chibi-yomi-words 1\nmail\tーメール\n",                        # ー with no vowel before it: layer 1 fails
])
def test_a_dictionary_file_out_of_its_format_is_refused(tmp_path, body):
    path = tmp_path / "words.tsv"
    path.write_text(body, encoding="utf-8")
    with pytest.raises(ValueError):
        load_dictionary(path)


def test_every_reading_of_the_packaged_dictionary_is_one_layer1_can_read():
    assert len(load_dictionary(WORDS)) > 1000

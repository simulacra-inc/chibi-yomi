import pytest

from chibi_yomi.words import WORDS, load_dictionary, substitute, write_dictionary


def test_english_words_are_replaced_whatever_their_case_and_only_as_whole_runs():
    words = {"push": "プッシュ", "python": "パイソン"}
    assert substitute("変更をpushしました", words) == "変更をプッシュしました"
    assert substitute("PUSHボタンとPython", words) == "プッシュボタンとパイソン"
    assert substitute("pushed", words) == "pushed"
    assert substitute("push1", words) == "プッシュ1"


def test_ascii_letters_beside_other_latin_letters_are_left_to_the_model():
    words = {"rich": "リッチ", "push": "プッシュ"}
    assert substitute("Zürichのrich", words) == "Zürichのリッチ"
    assert substitute("pushé push́ push", words) == "pushé push́ プッシュ"


def test_a_phrase_is_read_as_a_whole_before_its_words():
    words = {"thank": "サンク", "thank you": "サンキュー", "thank you for coming": "サンキューフォーカミング"}
    assert substitute("Thank youと言った", words) == "サンキューと言った"
    assert substitute("THANK  YOU FOR COMING!", words) == "サンキューフォーカミング!"
    assert substitute("Thank you forと書いた", words) == "サンキュー forと書いた"
    assert substitute("Thank, you", words) == "サンク, you"


def test_a_unit_is_read_only_right_after_a_number_and_in_its_own_case():
    assert substitute("12kVと30 mphと3min", {}) == "12キロボルトと30マイル毎時と3分"
    assert substitute("kVの表記", {}) == "kVの表記"
    assert substitute("12KVと5kV2", {}) == "12KVと5kV2"
    assert substitute("12mins", {"mins": "ミンズ"}) == "12ミンズ"


def test_a_dictionary_file_comes_back_as_written(tmp_path):
    path = tmp_path / "words.tsv"
    write_dictionary(path, {"Review": "レビュー", "push": "プッシュ", "Thank you": "サンキュー"})
    assert load_dictionary(path) == {"review": "レビュー", "push": "プッシュ", "thank you": "サンキュー"}


@pytest.mark.parametrize("body", [
    "word\treading\nreview\tレビュー\n",                         # the old header
    "chibi-yomi-words 2\nreview\n",                              # no reading
    "chibi-yomi-words 2\nreview\tレビュー\tllm\n",               # a third column
    "chibi-yomi-words 2\nit\tアイティー\n",                        # too short to be looked up
    "chibi-yomi-words 2\nthank  you\tサンキュー\n",                # two spaces in a phrase
    "chibi-yomi-words 1\nreview\tレビュー\n",                     # the format before phrases
    "chibi-yomi-words 2\nreview\tれびゅー\n",                      # not katakana
    "chibi-yomi-words 2\nmail\tーメール\n",                        # ー with no vowel before it: layer 1 fails
])
def test_a_dictionary_file_out_of_its_format_is_refused(tmp_path, body):
    path = tmp_path / "words.tsv"
    path.write_text(body, encoding="utf-8")
    with pytest.raises(ValueError):
        load_dictionary(path)


def test_every_reading_of_the_packaged_dictionary_is_one_layer1_can_read():
    assert len(load_dictionary(WORDS)) > 1000

import pytest

from chibi_yomi.text import BOUNDARIES, assemble, split_moras
from chibi_yomi.words import WORDS, Span, Words, load_dictionary, take_accents, take_kana, write_dictionary


def substitute(text, words):
    out, spans = Words(words).find(text)
    assert spans == []
    return out


def found(text, *words):
    """The spans of ``words`` in ``text`` as (what is written there, kana, accent)."""
    out, spans = Words({}).with_words(words).find(text)
    return [(out[s.start:s.end], s.kana, s.accent) for s in spans]


def read(kana, falls, bounds, spans):
    """The reading of ``kana``, one for each character, with ``spans``, when the accent head puts a fall after the moras
    ``falls`` and the boundaries ``bounds`` {mora: / or _}, and calls every mora long -> (tokens, long)."""
    text, places = take_kana([(k, i) for i, k in enumerate(kana)], spans)
    moras = split_moras(text)
    f = [j in falls for j in range(len(moras))]
    b = [BOUNDARIES.index(bounds.get(j, "")) for j in range(len(moras))]
    long = [True] * len(moras)
    take_accents(moras, spans, places, f, b, long, BOUNDARIES)
    return assemble(moras, f, b, BOUNDARIES), "".join("-" if v else "." for v in long)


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
    "chibi-yomi-words 2\n深津\tフカツ\n",                          # Japanese words came with 3
    "chibi-yomi-words 2\nmail\tメ'ール\n",                         # and accents too
    "chibi-yomi-words 3\n深津\n",
    "chibi-yomi-words 3\n 深津\tフカツ\n",                         # a sentence's edges are cut, so it would be missed
    "chibi-yomi-words 3\n深津\t\n",
    "chibi-yomi-words 3\n深津\t'\n",
    "chibi-yomi-words 3\n深津\tフ'カ'ツ\n",
    "chibi-yomi-words 3\n深津\tフカ/ツ\n",
    "chibi-yomi-words 3\n今日\tキ'ョウ\n",                         # inside a mora
    "chibi-yomi-words 3\n今日\tョウ\n",                            # would join the mora before it
])
def test_a_dictionary_file_out_of_its_format_is_refused(tmp_path, body):
    path = tmp_path / "words.tsv"
    path.write_text(body, encoding="utf-8")
    with pytest.raises(ValueError):
        load_dictionary(path)


def test_every_reading_of_the_packaged_dictionary_is_one_layer1_can_read():
    assert len(load_dictionary(WORDS)) > 1000


def test_a_dictionary_of_any_words_is_read_in_nfkc(tmp_path):
    path = tmp_path / "words.tsv"
    path.write_text("chibi-yomi-words 3\n深津\tフカ'ツ\nＧＰＴ\tｼﾞｰﾋﾟｰﾃｨｰ\nPush\tプ'ッシュ\n", encoding="utf-8")
    assert load_dictionary(path) == {"深津": "フカ'ツ", "GPT": "ジーピーティー", "push": "プ'ッシュ"}


def test_the_longest_word_is_found_and_a_later_reading_replaces_an_earlier_one():
    words = [("京都", "キョ'ウト"), ("東京都", "トーキョ'ート"), ("市場", "シジョウ"), ("市場", "イ'チバ")]
    assert found("東京都と京都の市場", *words) == [("東京都", "トーキョート", 3), ("京都", "キョウト", 1), ("市場", "イチバ", 1)]


def test_a_word_of_latin_letters_or_digits_is_found_as_written_and_not_inside_another():
    words = [("GPT", "ジーピーティー"), ("iPhone15", "アイフォーンフィフティーン"), ("3月", "サンガツ")]
    assert [w for w, *_ in found("GPTとiPhone15は3月", *words)] == ["GPT", "iPhone15", "3月"]
    assert found("gpt、GPTs、GPT4、iPhone150、13月、éGPT", *words) == []
    assert Words({}).with_words([("gpt", "ジーピーティー")]).find("GPT") == ("GPT", [])


def test_a_word_with_an_english_word_or_a_unit_in_it_is_kept_as_written():
    words = Words({"push": "プッシュ"}).with_words([("push通知", "プッシュツ'ーチ"), ("5kV", "ゴキロ")])
    assert words.find("push通知とpushと5kVと6kV") == ("push通知とプッシュと5kVと6キロボルト",
                                               [Span(0, 6, "プッシュツーチ", 4), Span(12, 15, "ゴキロ", None)])


def test_an_accent_of_an_english_word_is_for_its_kana_in_the_text():
    text, spans = Words({}).with_words([("push", "プ'ッシュ")]).find("変更をPUSHした")
    assert (text, spans) == ("変更をプッシュした", [Span(3, 7, "プッシュ", 1)])


def test_only_the_kana_of_a_words_characters_are_replaced():
    kana = [("フ", 0), ("カ", 0), ("ズ", 1), ("サ", 2), ("ン", 3)]
    assert take_kana(kana, [Span(0, 2, "フカツ", 2)]) == ("フカツサン", [(0, 3)])
    assert take_kana(kana, [Span(1, 2, "", None), Span(3, 4, "マ", None)]) == ("フカサマ", [(2, 2), (3, 4)])
    assert take_kana([("ア", 0)], [Span(1, 2, "イ", 0)]) == ("アイ", [(1, 2)])


def test_a_word_with_an_accent_starts_a_phrase_and_alone_sets_its_fall():
    name = [Span(2, 4, "フカツ", 2)]
    assert read("アノxxサンガ", {0, 3, 6}, {3: "/", 6: "/"}, name)[0] == "ア'ノ/フカ'ツサン/ガ"
    assert read("アノxxサンガイ", {5, 8}, {1: "_", 6: "/"}, name)[0] == "アノ_フカ'ツサン/ガイ'"
    assert read("アノxxサンガ", {5}, {}, [Span(2, 4, "フカツ", 0)])[0] == "アノ/フカツサンガ"
    assert read("アノxxサンガ", {5}, {}, [Span(2, 4, "フカツ", 3)])[0] == "アノ/フカツ'サンガ"


def test_the_accent_head_decides_for_a_word_without_an_accent_but_none_of_its_moras_is_long():
    assert read("アノxxサ", {3}, {2: "/"}, [Span(2, 4, "コウ", None)]) == ("アノコ/ウ'サ", "--..-")


def test_two_words_side_by_side_each_keep_their_accent():
    spans = [Span(0, 1, "ヤマダ", 0), Span(1, 2, "タロー", 1)]
    assert read("xxガ", {1, 5, 6}, {}, spans)[0] == "ヤマダ/タ'ローガ"

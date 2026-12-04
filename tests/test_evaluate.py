from chibi_yomi.evaluate import analysis_of, normalized, spoken, synthetic_reading, synthetic_references
from chibi_yomi.text import moras_of


def same(text, a, b):
    return synthetic_reading(text, a) == synthetic_reading(text, b)


def test_spoken_writes_lengthening_moras_as_long_vowels():
    assert spoken("トウキョウ") == spoken("トーキョー") == spoken("トオキョオ")
    assert spoken("オバアサン") == spoken("オバーサン")
    assert spoken("カワイイ") != spoken("カワイ")


def test_both_ways_of_reading_a_number_compare_equal():
    assert same("10分だけ貸して。", "ジュップンダケカシテ", "ジップンダケカシテ")
    assert same("8cmくらい余るよ。", "ハッセンチメートルクライアマルヨ", "ハッセンチクライアマルヨ")
    assert same("9／11（土）の朝", "クガツジュウイチニチドノアサ", "クガツジュウイチニチドヨウビノアサ")
    assert same("成長率は0.7%", "セイチョウリツワゼロテンナナパーセント", "セイチョウリツワレイテンナナパーセント")
    assert same("トムはコーヒーを２〜３杯飲みます。", "トムワコーヒーヲニサンバイノミマス", "トムワコーヒーヲニカラサンバイノミマス")


def test_a_range_may_say_its_unit_once():
    assert same("ベルトを1〜3cm緩める", "ベルトヲイッセンチカラサンセンチメートルユルメル", "ベルトヲイチカラサンセンチユルメル")
    assert same("端末に2〜5GBの空き", "タンマツニニギガカラゴギガバイトノアキ", "タンマツニニカラゴギガバイトノアキ")


def test_any_way_through_the_accepted_readings_of_the_phrases_is_right():
    row = {"text": "RAFの写真", "kana": "アールエーエフノシャシン",
           "readings": [["アールエーエフノ", "ラフノ"], ["シャシン"]]}
    refs = synthetic_references(row)
    assert synthetic_reading(row["text"], "ラフノシャシン") in refs
    assert synthetic_reading(row["text"], "アールエーエフノシャシン") in refs
    assert synthetic_reading(row["text"], "ラフノシャシンニ") not in refs
    assert synthetic_references({"text": "RAFの写真", "kana": "ラフノシャシン"}) == {"ラフノシャシン"}


def test_wrong_readings_stay_wrong():
    assert not same("10分だけ貸して。", "ジュップンダケカシテ", "ジュップダケカシテ")
    assert not same("1／4残ってる", "ヨンブンノイチノコッテル", "イチブンノヨンノコッテル")
    assert not same("2〜3日遅れて", "フツカカラミッカオクレテ", "フカラミッカオクレテ")
    assert not same("8～36文字", "ハチカラサンジュウロクモジ", "ハチサンジュウロクモジ")
    assert not same("€12を差し引きます", "ジュウニユーロヲサシヒキマス", "ジュウニユーヲサシヒキマス")
    assert not same("パンは1〜2分温める", "パンワイップンカラニフンアタタメル", "パンワイッカラニフンアタタメル")


def test_readings_compare_kana_form_and_spoken_form_alike():
    assert normalized(moras_of("トウキョウ")) == normalized(moras_of("トーキョー"))
    assert normalized(moras_of("トウキョウ")) != normalized(moras_of("トキョウ"))
    assert normalized(moras_of("カウ")) != normalized(moras_of("カー"))


def test_a_flat_phrase_is_high_from_its_second_mora_and_odaka_is_flat_within_the_phrase():
    assert analysis_of("ハシガ").pitch == ["L", "H", "H"]
    assert analysis_of("ハシ'").pitch == ["L", "H"]
    assert analysis_of("ハ'シ").pitch == ["H", "L"]

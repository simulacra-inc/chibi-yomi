"""Units and the English word dictionary, read as kana in place of the Latin letters before the model reads a sentence."""
import re
from pathlib import Path

from .text import moras_of

DICTIONARY = "chibi-yomi-words 2"
WORDS = Path(__file__).with_name("words.tsv")      # the standard dictionary, which prepare/english.py makes
WORD = re.compile(r"[A-Za-z]{4,}")
PHRASE = re.compile(r"[A-Za-z]+(?: [A-Za-z]+)+")
# The Latin letters other than ASCII ones, as ranges of a character class. A run of ASCII letters beside one of them or
# beside a combining mark is a piece of a longer word (the rich of Zürich), which the dictionary does not replace.
OTHER_LATIN = "À-ÖØ-öø-ɏḀ-ỿ"
LETTERS = re.compile(rf"[A-Za-z{OTHER_LATIN}̀-ͯ]+")
DIGITS = set("0123456789")
KANA_ONLY = re.compile(r"[ァ-ヺー]+")

# Units written in letters, read in place of the letters when they come right after a number (a space between them is
# dropped), since the model misreads many of them (12kV as ケーブイト, 12GW as ゴールデンウィーク). Only units of two or
# more letters that mean nothing else after a number are here, matched in their exact case; single letters (5G, 4K,
# 2B), the units read two ways (cm: センチ and センチメートル) and those the model reads right are left to the model.
UNITS = {
    "ft": "フィート", "yd": "ヤード", "oz": "オンス", "lb": "ポンド", "lbs": "ポンド", "kL": "キロリットル",
    "ms": "ミリ秒", "sec": "秒", "min": "分", "mph": "マイル毎時",
    "kV": "キロボルト", "mA": "ミリアンペア", "Wh": "ワットアワー", "mAh": "ミリアンペアアワー", "mH": "ミリヘンリー",
    "kPa": "キロパスカル", "MPa": "メガパスカル", "GPa": "ギガパスカル", "atm": "気圧", "bar": "バール",
    "kB": "キロバイト", "bps": "ビーピーエス", "kbps": "キロビーピーエス", "Mbps": "メガビーピーエス",
    "Gbps": "ギガビーピーエス",
    "kJ": "キロジュール", "MJ": "メガジュール", "cal": "カロリー",
    "eV": "エレクトロンボルト", "keV": "キロエレクトロンボルト", "MeV": "メガエレクトロンボルト",
    "GeV": "ギガエレクトロンボルト", "TeV": "テラエレクトロンボルト",
    "Da": "ダルトン", "kDa": "キロダルトン", "lx": "ルクス", "lm": "ルーメン", "px": "ピクセル", "pt": "ポイント",
    "Gy": "グレイ", "mGy": "ミリグレイ", "Sv": "シーベルト", "mSv": "ミリシーベルト", "Bq": "ベクレル",
    "kBq": "キロベクレル", "kN": "キロニュートン",
}


def check_word(word, reading):
    """-> the dictionary's key for ``word``. A word is four or more ASCII letters, since shorter ones can change their
    reading with their case (IT and it); a phrase is two or more words of any length joined by single spaces (thank
    you), read as a whole. A reading is katakana and ー that moras_of reads on its own, so it does not start with ー,
    whose vowel would come from the word before it."""
    if not (WORD.fullmatch(word) or PHRASE.fullmatch(word)) or not KANA_ONLY.fullmatch(reading):
        raise ValueError(f"not a word of four or more letters or a phrase, and its katakana: {word!r} {reading!r}")
    try:
        moras_of(reading)
    except ValueError as e:
        raise ValueError(f"a reading layer 1 cannot read: {word!r} {reading!r} ({e})") from e
    return word.lower()


def load_dictionary(path):
    """An English word dictionary: the line chibi-yomi-words 2, then a word or phrase, a tab and its kana a line ->
    {word or phrase in lower case: kana}."""
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    if not lines or lines[0] != DICTIONARY:
        raise ValueError(f"{path} does not start with the line {DICTIONARY}")
    words = {}
    for number, line in enumerate(lines[1:], 2):
        parts = line.split("\t")
        if len(parts) != 2:
            raise ValueError(f"{path}:{number} is not a word, a tab and its reading")
        words[check_word(*parts)] = parts[1]
    return words


def write_dictionary(path, words):
    """{word: kana} -> a dictionary file, words sorted."""
    lines = [DICTIONARY] + [f"{check_word(w, r)}\t{r}" for w, r in sorted(words.items())]
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


def unit_at(text, start, end):
    """The run of letters text[start:end] read as a unit -> (where its replacement starts, the reading), or None if it is
    not one of UNITS right after a digit (or a digit and a space) and before anything but a digit."""
    reading = UNITS.get(text[start:end])
    if reading is None or text[end:end + 1] in DIGITS:
        return None
    if text[start - 1:start] in DIGITS:
        return start, reading
    if text[start - 1:start] == " " and text[start - 2:start - 1] in DIGITS:
        return start - 1, reading
    return None


def in_dictionary(text, runs, words, longest):
    """The longest phrase or word of ``words`` that starts at runs[0] -> (how many runs it takes, its reading), or None.
    The runs of a phrase must be joined by spaces alone."""
    for n in range(min(longest, len(runs)), 0, -1):
        if any(text[runs[j][1]:runs[j + 1][0]].strip(" ") for j in range(n - 1)):
            continue
        key = " ".join(text[s:e] for s, e in runs[:n]).lower()
        if key in words:
            return n, words[key]
    return None


def substitute(text, words):
    """``text`` with each run of ASCII letters that is a unit after a number (UNITS) read as one, and each that the
    dictionary ``words`` has replaced by its kana, in any case: a phrase (runs joined by spaces) before a word, the
    longest first. Only whole runs are replaced, and a run of Latin letters with any that are not ASCII (Zürich) is left
    to the model."""
    runs = [m.span() for m in LETTERS.finditer(text) if m.group().isascii()]
    longest = max((key.count(" ") + 1 for key in words), default=1)
    out, pos, i = [], 0, 0
    while i < len(runs):
        start, end = runs[i]
        unit = unit_at(text, start, end)
        found = in_dictionary(text, runs[i:], words, longest) if unit is None else None
        if unit is not None:
            out += [text[pos:unit[0]], unit[1]]
            pos, i = end, i + 1
        elif found is not None:
            out += [text[pos:start], found[1]]
            pos, i = runs[i + found[0] - 1][1], i + found[0]
        else:
            i += 1
    return "".join(out) + text[pos:]

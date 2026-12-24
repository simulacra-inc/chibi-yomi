"""Words whose readings are given: units, a dictionary's words, and where a sentence has them.

An English word is replaced by its kana before the model reads the sentence. Any other word stays as written, and its kana
take the place of those the reading head gives for its characters, before the accent head: of 13,243 nouns of JSUT, 11,606
got the accent people wrote that way, and 6,372 with katakana put into the sentence (2026-12-24).
"""
import itertools
import re
from bisect import bisect_left, bisect_right
from pathlib import Path
from typing import NamedTuple

from .text import SMALL, moras_of, normalize, split_moras

ENGLISH = "chibi-yomi-words 2"         # the first line of a dictionary of English words without accents
DICTIONARY = "chibi-yomi-words 3"      # and of one of any words
WORDS = Path(__file__).with_name("words.tsv")      # the standard dictionary, which prepare/english.py makes
WORD = re.compile(r"[A-Za-z]{4,}")
PHRASE = re.compile(r"[A-Za-z]+(?: [A-Za-z]+)+")
# The Latin letters other than ASCII ones, as ranges of a character class. A run of ASCII letters beside one of them or
# beside a combining mark is a piece of a longer word (the rich of Zürich), which the dictionary does not replace.
OTHER_LATIN = "À-ÖØ-öø-ɏḀ-ỿ"
LETTERS = re.compile(rf"[A-Za-z{OTHER_LATIN}̀-ͯ]+")
INSIDE_RUN = re.compile(rf"[0-9A-Za-z{OTHER_LATIN}̀-ͯ]{{2}}")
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


class Span(NamedTuple):
    """A word whose reading is given: the characters [start, end) of the text the model reads, its kana, and its accent
    (the number of moras before the pitch falls, 0 where it does not, None where the accent head decides)."""
    start: int
    end: int
    kana: str
    accent: int | None


def inside_run(text, at):
    """Whether ``at`` is between two Latin letters or digits."""
    return at > 0 and INSIDE_RUN.fullmatch(text, at - 1, at + 1) is not None


def is_english(word):
    """Whether ``word`` is replaced by its kana before the model reads the sentence, in any case: four or more ASCII
    letters, since shorter ones can change their reading with their case (IT and it), or a phrase of two or more words
    of any length joined by single spaces (thank you), read as a whole."""
    return bool(WORD.fullmatch(word) or PHRASE.fullmatch(word))


def check_word(word, reading):
    """-> the key of an English ``word`` in a dictionary. Its reading is katakana and ー that moras_of reads on its own,
    so it does not start with ー, whose vowel would come from the word before it."""
    if not is_english(word) or not KANA_ONLY.fullmatch(reading):
        raise ValueError(f"not a word of four or more letters or a phrase, and its katakana: {word!r} {reading!r}")
    try:
        moras_of(reading)
    except ValueError as e:
        raise ValueError(f"a reading layer 1 cannot read: {word!r} {reading!r} ({e})") from e
    return word.lower()


def kana_and_accent(reading):
    """A reading, katakana with at most one ' after the mora the pitch falls after -> (kana, accent): フカ'ツ 2, サクラ' 3
    (it falls after the word), 'サクラ 0 (it does not fall), サクラ None (left to the accent head)."""
    before, mark, after = reading.partition("'")
    kana = before + after
    if not KANA_ONLY.fullmatch(kana):
        raise ValueError(f"not katakana with at most one ': {reading!r}")
    moras_of(kana)
    if split_moras(before) + split_moras(after) != split_moras(kana):
        raise ValueError(f"' inside a mora: {reading!r}")
    return kana, len(split_moras(before)) if mark else None


def entry(word, reading):
    """A word of any script and its reading, with or without an accent -> its (key, reading) in a dictionary, in NFKC as
    the sentences are."""
    word, reading = normalize(word), normalize(reading)
    if not word or word != word.strip() or any(c in word for c in "\t\r\n"):
        raise ValueError(f"not a word: {word!r}")
    try:
        kana, _ = kana_and_accent(reading)
        if kana[0] in SMALL:       # it would join the last mora before the word
            raise ValueError(f"starts with a small kana: {reading!r}")
    except ValueError as e:
        raise ValueError(f"the reading of {word!r}: {e}") from e
    return word.lower() if is_english(word) else word, reading


def load_dictionary(path):
    """A dictionary file: its first line, then a word, a tab and its reading a line -> {key: reading}. After
    chibi-yomi-words 2 the words are English and have no accents (check_word); after chibi-yomi-words 3 they are of any
    script, with or without one (entry)."""
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    if not lines or lines[0] not in (ENGLISH, DICTIONARY):
        raise ValueError(f"{path} does not start with the line {ENGLISH} or {DICTIONARY}")
    words = {}
    for number, line in enumerate(lines[1:], 2):
        parts = line.split("\t")
        if len(parts) != 2:
            raise ValueError(f"{path}:{number} is not a word, a tab and its reading")
        key, reading = entry(*parts) if lines[0] == DICTIONARY else (check_word(*parts), parts[1])
        words[key] = reading
    return words


def write_dictionary(path, words):
    """{English word: kana} -> a dictionary file, words sorted."""
    lines = [ENGLISH] + [f"{check_word(w, r)}\t{r}" for w, r in sorted(words.items())]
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


class Words:
    """The words of a dictionary, {key: reading} as load_dictionary gives them, and where a sentence has them."""

    def __init__(self, readings):
        self.readings = readings
        self.english = {key for key in readings if is_english(key)}
        self.others = readings.keys() - self.english
        self.longest_phrase = max((key.count(" ") + 1 for key in self.english), default=1)
        self.longest = max(map(len, self.others), default=0)

    def with_words(self, words):
        """These words and those of ``words`` [(word, reading)], which replace the readings of the same words here."""
        return Words(self.readings | dict(entry(word, reading) for word, reading in words))

    def english_at(self, text, runs):
        """The longest English phrase or word that starts at runs[0] -> (its end, its reading), or None. The runs of a
        phrase must be joined by spaces alone."""
        for n in range(min(self.longest_phrase, len(runs)), 0, -1):
            if any(text[runs[j][1]:runs[j + 1][0]].strip(" ") for j in range(n - 1)):
                continue
            key = " ".join(text[s:e] for s, e in runs[:n]).lower()
            if key in self.english:
                return runs[n - 1][1], self.readings[key]
        return None

    def other_at(self, text, start):
        """The longest word that is not English and is written at text[start:] -> (its end, its reading), or None. A word
        that starts or ends with a Latin letter or a digit is not found beside another (the GPT of GPTs, the 3月 of
        13月)."""
        if inside_run(text, start):
            return None
        for end in range(min(start + self.longest, len(text)), start, -1):
            if text[start:end] in self.others and not inside_run(text, end):
                return end, self.readings[text[start:end]]
        return None

    def find(self, text):
        """A sentence in NFKC -> (the text the model reads, [Span]). From left to right, the longest word at each place is
        taken. Units and English words are replaced by their kana here, and have a Span only for an accent; other words
        stay as they are written and have a Span for their kana, which take_kana puts in after the reading head. Only whole
        runs of ASCII letters are English words, and a run with a Latin letter that is not ASCII (Zürich) is left to the
        model."""
        runs = [m.span() for m in LETTERS.finditer(text) if m.group().isascii()]
        first = {start: i for i, (start, _) in enumerate(runs)}
        out, spans, done, at = "", [], 0, 0
        while at < len(text):
            unit = english = None
            if at in first:
                unit = unit_at(text, *runs[first[at]])
                english = (runs[first[at]][1], unit[1]) if unit else self.english_at(text, runs[first[at]:])
            other = self.other_at(text, at)
            if other and english and other[0] < english[0]:
                other = None
            if not other and not english:
                at += 1
                continue
            end, reading = other or english
            start = unit[0] if unit and not other else at
            kana, accent = (reading, None) if unit and not other else kana_and_accent(reading)
            out += text[done:start]
            written = text[start:end] if other else kana
            if other or accent is not None:
                spans.append(Span(len(out), len(out) + len(written), kana, accent))
            out += written
            done = at = end
        return out + text[done:], spans


def take_kana(kana, spans):
    """The kana the reading head gave, [(kana, index of its character)], with those of each span's characters replaced by
    the span's -> (the kana, where each span's are in it as [(start, end)])."""
    out, places, i = "", [], 0
    for span in spans:
        while i < len(kana) and kana[i][1] < span.start:
            out += kana[i][0]
            i += 1
        while i < len(kana) and kana[i][1] < span.end:
            i += 1
        places.append((len(out), len(out) + len(span.kana)))
        out += span.kana
    return out + "".join(k for k, _ in kana[i:]), places


def take_accents(moras, spans, places, falls, bounds, long, boundaries):
    """Changes the accent head's answers for each mora so that the spans, at ``places`` in the kana of ``moras``, are said
    as given. A reading writes its long vowels with ー, so none of its moras is made long. A word with an accent starts a
    phrase (after a pause if the accent head put one there), has no boundary inside, and is the only one in its phrase to
    set where the pitch falls, particles after it included."""
    ends = list(itertools.accumulate(map(len, moras)))
    words = [(bisect_right(ends, start), bisect_left(ends, end), span.accent) for span, (start, end) in zip(spans, places)]
    for first, last, accent in words:
        long[first:last + 1] = [False] * (last + 1 - first)
        if accent is not None:
            bounds[first:last] = [0] * (last - first)
            if first and not bounds[first - 1]:
                bounds[first - 1] = boundaries.index("/")
    for first, last, accent in words:
        if accent is not None:
            end = next((j for j in range(last, len(moras)) if bounds[j]), len(moras) - 1)
            falls[first:end + 1] = [j + 1 == accent for j in range(end + 1 - first)]

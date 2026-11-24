"""The model's text processing: kana and moras, the English word dictionary, the reading notation and layer 1.

A reading is katakana with three marks: ' after the mora the pitch falls after (none in a flat phrase, at the end of
an odaka phrase), / between accent phrases and _ between phrases with a pause.
"""
import re
import unicodedata
from pathlib import Path

LAYOUT = "ja-l1-1"
DICTIONARY = "chibi-yomi-words 1"
WORDS = Path(__file__).with_name("words.tsv")      # the standard dictionary, which prepare/english.py makes
WORD = re.compile(r"[A-Za-z]{4,}")
KANA_ONLY = re.compile(r"[ァ-ヺー]+")

SMALL = set("ァィゥェォャュョヮ")
ONE = {
    "ア": "a", "イ": "i", "ウ": "u", "エ": "e", "オ": "o",
    "カ": "k a", "キ": "k i", "ク": "k u", "ケ": "k e", "コ": "k o",
    "ガ": "g a", "ギ": "g i", "グ": "g u", "ゲ": "g e", "ゴ": "g o",
    "サ": "s a", "シ": "sh i", "ス": "s u", "セ": "s e", "ソ": "s o",
    "ザ": "z a", "ジ": "j i", "ズ": "z u", "ゼ": "z e", "ゾ": "z o",
    "タ": "t a", "チ": "ch i", "ツ": "ts u", "テ": "t e", "ト": "t o",
    "ダ": "d a", "ヂ": "j i", "ヅ": "z u", "デ": "d e", "ド": "d o",
    "ナ": "n a", "ニ": "n i", "ヌ": "n u", "ネ": "n e", "ノ": "n o",
    "ハ": "h a", "ヒ": "h i", "フ": "f u", "ヘ": "h e", "ホ": "h o",
    "バ": "b a", "ビ": "b i", "ブ": "b u", "ベ": "b e", "ボ": "b o",
    "パ": "p a", "ピ": "p i", "プ": "p u", "ペ": "p e", "ポ": "p o",
    "マ": "m a", "ミ": "m i", "ム": "m u", "メ": "m e", "モ": "m o",
    "ヤ": "y a", "ユ": "y u", "ヨ": "y o",
    "ラ": "r a", "リ": "r i", "ル": "r u", "レ": "r e", "ロ": "r o",
    "ワ": "w a", "ヰ": "i", "ヱ": "e", "ヲ": "o", "ン": "N", "ッ": "cl", "ヴ": "v u",
    "ヷ": "v a", "ヸ": "v i", "ヹ": "v e", "ヺ": "v o",
    "ァ": "a", "ィ": "i", "ゥ": "u", "ェ": "e", "ォ": "o", "ャ": "y a", "ュ": "y u", "ョ": "y o", "ヮ": "w a",
}
TWO = {}
for _head, _consonant in [("キ", "ky"), ("ギ", "gy"), ("シ", "sh"), ("ジ", "j"), ("チ", "ch"), ("ニ", "ny"),
                          ("ヒ", "hy"), ("ビ", "by"), ("ピ", "py"), ("ミ", "my"), ("リ", "ry"), ("ヂ", "j")]:
    for _small, _vowel in [("ャ", "a"), ("ュ", "u"), ("ョ", "o"), ("ェ", "e")]:
        TWO[_head + _small] = f"{_consonant} {_vowel}"
TWO.update({
    "ファ": "f a", "フィ": "f i", "フェ": "f e", "フォ": "f o", "フュ": "fy u", "フャ": "fy a", "フョ": "fy o",
    "ティ": "t i", "ディ": "d i", "トゥ": "t u", "ドゥ": "d u", "テュ": "ty u", "デュ": "dy u",
    "テャ": "ty a", "テョ": "ty o", "デャ": "dy a", "デョ": "dy o",
    "ウィ": "w i", "ウェ": "w e", "ウォ": "w o",
    "ヴァ": "v a", "ヴィ": "v i", "ヴェ": "v e", "ヴォ": "v o",
    "ツァ": "ts a", "ツィ": "ts i", "ツェ": "ts e", "ツォ": "ts o",
    "スィ": "s i", "ズィ": "z i", "イェ": "y e",
    "クァ": "kw a", "クィ": "kw i", "クェ": "kw e", "クォ": "kw o", "クヮ": "kw a",
    "グァ": "gw a", "グィ": "gw i", "グェ": "gw e", "グォ": "gw o", "グヮ": "gw a",
})
VOWELS = set("aiueo")
MARKS = str.maketrans("", "", "'/_？")

# The tables a new model is trained with; a checkpoint carries its own copy in config.json.
KANA = [chr(c) for c in range(ord("ァ"), ord("ヺ") + 1)] + ["ー"]
TOKENS = ["<blank>"] + KANA
MORAS = ["<pad>", "<unk>"] + sorted(set(ONE) | set(TWO) | {"ー"})
BOUNDARIES = ["", "/", "_"]


def normalize(text):
    """NFKC, so that full-width digits and letters become half-width."""
    return unicodedata.normalize("NFKC", text)


class NothingToRead(ValueError):
    """A sentence whose reading has no kana (only symbols or emoji)."""


def check_word(word, reading):
    """-> the dictionary's key for ``word``. A word is four or more ASCII letters, since shorter ones can change their
    reading with their case (IT and it); a reading is katakana and ー that moras_of reads on its own, so it does not
    start with ー, whose vowel would come from the word before it."""
    if not WORD.fullmatch(word) or not KANA_ONLY.fullmatch(reading):
        raise ValueError(f"not a word of four or more letters and its katakana: {word!r} {reading!r}")
    try:
        moras_of(reading)
    except ValueError as e:
        raise ValueError(f"a reading layer 1 cannot read: {word!r} {reading!r} ({e})") from e
    return word.lower()


def load_dictionary(path):
    """An English word dictionary: the line chibi-yomi-words 1, then a word, a tab and its kana a line -> {word in lower
    case: kana}."""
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


def substitute(text, words):
    """Replace each whole run of ASCII letters that is in ``words``, in any case."""
    out, run = [], []

    def flush():
        word = "".join(run)
        out.append(words.get(word.lower(), word))
        run.clear()

    for c in text:
        if c.isascii() and c.isalpha():
            run.append(c)
        else:
            flush()
            out.append(c)
    flush()
    return "".join(out)


def split_moras(kana):
    """Kana -> the kana of each mora (ー, ッ and ン are moras of their own)."""
    out, i = [], 0
    while i < len(kana):
        pair = kana[i:i + 2]
        if len(pair) == 2 and pair[1] in SMALL and pair in TWO:
            out.append(pair)
            i += 2
        else:
            out.append(kana[i])
            i += 1
    return out


def moras_of(kana, starts=None):
    """Kana -> the phonemes of each mora. ー repeats the vowel before it (ンー is ン once more). ``starts``, when
    given, receives the index in ``kana`` where each mora begins. Raises ValueError on anything that is not kana."""
    out, i = [], 0
    while i < len(kana):
        if starts is not None:
            starts.append(i)
        pair = kana[i:i + 2]
        if len(pair) == 2 and pair[1] in SMALL and pair in TWO:
            out.append(tuple(TWO[pair].split()))
            i += 2
            continue
        char = kana[i]
        if char == "ー":
            if out and out[-1] == ("N",):
                out.append(("N",))
                i += 1
                continue
            last = next((p for m in reversed(out) for p in reversed(m) if p in VOWELS), None)
            if last is None:
                raise ValueError("ー with no vowel before it")
            out.append((last,))
        elif char in ONE:
            out.append(tuple(ONE[char].split()))
        else:
            raise ValueError(f"not a kana: {char}")
        i += 1
    return out


def vowel(mora):
    return next((p for p in reversed(mora) if p in VOWELS), None)


def assemble(moras, falls, bounds, boundaries):
    """Moras with, for each, whether the pitch falls after it and the index in ``boundaries`` of the boundary after
    it -> the reading with its marks. No boundary follows the last mora."""
    out = []
    for j, mora in enumerate(moras):
        out.append(mora)
        if falls[j]:
            out.append("'")
        if j + 1 < len(moras) and bounds[j]:
            out.append(boundaries[bounds[j]])
    return "".join(out)


def layer1(text, tokens, long):
    """The text the model read, its reading with marks and the long-vowel answer of each mora -> layer 1 of layout
    ja-l1-1: (symbols, pitch).

    * Kana become phonemes; a ウ after an o and an イ after an e become the vowel before them where ``long`` says so.
    * Pitch, phrase by phrase in the Tokyo pattern: 3 on the mora the pitch falls after (and on the last mora of an
      odaka phrase), 2 on the other high moras, 1 on the low ones, 0 on symbols that are not phonemes.
    * / becomes <sp> and _ becomes _. The end of the sentence comes from the symbols after its last word: ? for ?,
      ! for !, _ for any other symbol. <bos> and <eos> enclose the sentence.
    """
    phrases, current = [], ""
    for c in tokens:
        if c in "/_":
            phrases.append((current, c))
            current = ""
        elif c != "？":
            current += c
    phrases.append((current, ""))
    moras, high, breaks, falls_at_end = [], [], [], []
    for phrase, separator in phrases:
        plain = phrase.replace("'", "")
        if not plain:
            continue
        these = moras_of(plain)
        n = len(these)
        at = phrase.find("'")
        nucleus = len(moras_of(phrase[:at])) if at > 0 else n
        if nucleus >= n:
            nucleus = 0
        for j in range(n):
            high.append(j == 0 if nucleus == 1 else j > 0 and (nucleus == 0 or j < nucleus))
            breaks.append(None)
            falls_at_end.append(False)
        moras += these
        if phrase.endswith("'"):
            falls_at_end[-1] = True
        if separator:
            breaks[-1] = separator
    if not moras:
        raise NothingToRead("nothing to read")
    if len(long) != len(moras):
        raise ValueError(f"{len(long)} long-vowel answers for {len(moras)} moras")
    breaks[-1] = None
    spoken = []
    for j, mora in enumerate(moras):
        if spoken:
            before = vowel(spoken[-1])
            candidate = len(mora) == 1 and (before, mora[0]) in (("o", "u"), ("e", "i"))
            if candidate and long[j]:
                mora = (before,)
        spoken.append(mora)
    symbols, pitch = ["<bos>"], [0]
    for j, mora in enumerate(spoken):
        last_of_phrase = breaks[j] is not None or j + 1 == len(spoken)
        value = 1 if not high[j] else (3 if not last_of_phrase and not high[j + 1] else 2)
        if falls_at_end[j]:
            value = 3
        for p in mora:
            symbols.append(p)
            pitch.append(value)
        if breaks[j]:
            symbols.append("<sp>" if breaks[j] == "/" else "_")
            pitch.append(0)
    trailing = ""
    for c in reversed(text.strip()):
        if c.isalnum() or c == "_":
            break
        trailing = c + trailing
    final = "?" if "?" in trailing else "!" if "!" in trailing else "_" if trailing.strip() else ""
    if final:
        symbols.append(final)
        pitch.append(0)
    symbols.append("<eos>")
    pitch.append(0)
    return symbols, pitch

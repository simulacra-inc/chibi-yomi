"""Labels from Haqumei: the reading, the accent and the long vowels of a sentence.

Phrases come from Haqumei's NJD (a word with chain_flag 1 joins the phrase before it), the pitch of a phrase falls
where the acc of its first word says, the reading is each word's pron in the kana form (particles ワ, エ, ヲ; 言う as
イウ), a boundary is _ after a punctuation mark and / otherwise, and a ウ or イ is said long where a second run without
revert_long_vowels writes ー.
"""
import unicodedata
from itertools import accumulate

from ..text import BOUNDARIES, moras_of, normalize, split_moras, vowel

PAUSE_READS = {"、", "？", "?", "！", "!"}


def accent_labels(reading):
    """A reading with marks -> (kana, moras, falls, bounds), the answers of the accent head; None if a mark is not at
    the end of a mora."""
    plain, marks = [], []
    for ch in reading:
        if ch in "'/_":
            marks.append((len(plain), ch))
        elif ch != "？":
            plain.append(ch)
    kana = "".join(plain)
    moras = split_moras(kana)
    end_of = {e: j for j, e in enumerate(accumulate(len(m) for m in moras))}
    falls, bounds = [0] * len(moras), [0] * len(moras)
    for pos, mark in marks:
        j = end_of.get(pos)
        if j is None:
            return None
        if mark == "'":
            falls[j] = 1
        else:
            bounds[j] = max(bounds[j], BOUNDARIES.index(mark))
    if moras:
        bounds[-1] = 0
    return kana, moras, falls, bounds


_engines = {}


def engine(spoken=False):
    """Haqumei set for the kana form, or (``spoken``) for the spoken form of long vowels. One of each per process."""
    if spoken not in _engines:
        import haqumei
        _engines[spoken] = haqumei.Haqumei(
            predict_nani=True, predict_kana_english=True, revert_long_vowels=not spoken, revert_yotsugana=True,
            normalize_iu=haqumei.IuPronunciation.Iu)
    return _engines[spoken]


def reading_of(text):
    """A sentence (NFKC) -> its reading with marks, or None."""
    phrases, separators = [], []          # [reading, acc] for each phrase; the boundary after each
    pending_pause = False
    for word in engine().run_frontend(text):
        reading = word.pron.replace("’", "").replace("'", "")
        if word.read in PAUSE_READS or word.pron in PAUSE_READS:
            pending_pause = True
            continue
        if not reading or word.mora_size == 0:
            continue
        if phrases and word.chain_flag == 1 and not pending_pause:
            phrases[-1][0] += reading
        else:
            if phrases:
                separators.append("_" if pending_pause else "/")
            phrases.append([reading, word.acc])
        pending_pause = False
    if not phrases:
        return None
    out = []
    for k, (reading, acc) in enumerate(phrases):
        starts = []
        try:
            moras = moras_of(reading, starts)
        except ValueError:
            return None
        if 0 < acc < len(moras):
            out.append(reading[:starts[acc]] + "'" + reading[starts[acc]:])
        else:
            out.append(reading + ("'" if acc >= len(moras) else ""))     # ' only for odaka; none for flat
        if k < len(separators):
            out.append(separators[k])
    return "".join(out)


def long_flags(text):
    """A sentence (NFKC) -> (its kana, for each mora whether it is said as the vowel before it), or None."""
    words_a, words_b = engine().run_frontend(text), engine(spoken=True).run_frontend(text)
    if len(words_a) != len(words_b):
        return None
    kana, flags = [], []
    for a, b in zip(words_a, words_b):
        ka, kb = (w.pron.replace("’", "").replace("'", "") for w in (a, b))
        if a.read in PAUSE_READS or a.pron in PAUSE_READS or not ka or a.mora_size == 0:
            continue
        ma, mb = split_moras(ka), split_moras(kb)
        if len(ma) != len(mb):
            return None
        kana.append(ka)
        flags += [y == "ー" and x in ("ウ", "イ") for x, y in zip(ma, mb)]
    return "".join(kana), flags


def long_labels(text, kana):
    """For each mora of ``kana``: 0 (not a ウ after o or イ after e), 1 (one, said as written), 2 (one, said long).
    None if Haqumei's kana differ from ``kana``."""
    found = long_flags(text)
    if found is None or found[0] != kana or len(found[1]) != len(split_moras(kana)):
        return None
    phones = moras_of(kana)
    out = []
    for j, mora in enumerate(phones):
        candidate = (j > 0 and len(mora) == 1 and mora[0] in ("u", "i")
                     and (vowel(phones[j - 1]), mora[0]) in (("o", "u"), ("e", "i")))
        out.append((2 if found[1][j] else 1) if candidate else 0)
    return out


def safe_reading(text):
    """Haqumei's reading of a sentence, or None where Haqumei raises; such sentences are left out of the data."""
    try:
        return reading_of(unicodedata.normalize("NFKC", text))
    except Exception:
        return None


def label(text):
    """A sentence -> (model input, kana, falls, bounds, long labels or None), or None if Haqumei cannot read it."""
    reading = safe_reading(text)
    if not reading:
        return None
    labels = accent_labels(reading)
    if labels is None:
        return None
    kana, _, falls, bounds = labels
    return normalize(text), kana, falls, bounds, long_labels(normalize(text), kana)

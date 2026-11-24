"""Making the standard English word dictionary (text.load_dictionary reads it): English words -> kana.

* Words: the 20,000 commonest runs of two or more Latin letters in the Wikipedia sentences (counted in lower case,
  Roman numerals left out), keeping those of four or more letters that are not abbreviations. A word is an
  abbreviation if Wikipedia writes it all in capitals 80 % of the time or more (NHK, FIFA): the model reads those.
* Readings: the commonest reading the LLM gave the word in the synthetic data's training sentences, counted only
  where the kana written around the word pin its reading down; for words it never read so, Haqumei's (Haqumei reads
  unknown English words with Kanalizer).
* Words outside the 20,000 that the LLM read in the training sentences are added too.
* checked-readings.tsv replaces the readings found wrong when every entry of the dictionary was read on 2026-11-24:
  about one in five of Haqumei's and one in a hundred of the LLM's.

Only training sentences are used, so that no evaluation sentence's reading gets into the list.
"""
import collections
import gzip
import json
import re
import unicodedata
from multiprocessing import Pool
from pathlib import Path

from ..text import MARKS, load_dictionary, moras_of, write_dictionary
from .haqumei import safe_reading
from .synthetic import anchor_pattern, is_symbol

# A run of ASCII letters beside another Latin letter is a piece of a longer word: Hergé gave herg, Führer hrer.
OTHER_LATIN = "À-ÖØ-öø-ɏḀ-ỿ"
LATIN = re.compile(rf"(?<![A-Za-z{OTHER_LATIN}])[A-Za-z]{{2,}}(?![A-Za-z{OTHER_LATIN}])")
WORD = re.compile(r"[A-Za-z]{4,}")
PAIR = re.compile(r"([^{}]*)\{([^}]*)\}")
TOP = 20000
ROMAN = re.compile(r"^(?=[ivxlcdm]+$)m{0,3}(cm|cd|d?c{0,3})(xc|xl|l?x{0,3})(ix|iv|v?i{0,3})$")
CHECKED = Path(__file__).with_name("checked-readings.tsv")


def count(part):
    """One file of Wikipedia sentences -> (occurrences, all-capital occurrences) of each word in lower case."""
    total, upper = collections.Counter(), collections.Counter()
    with gzip.open(part, "rt", encoding="utf-8") as f:
        for line in f:
            for w in LATIN.findall(unicodedata.normalize("NFKC", line)):
                total[w.lower()] += 1
                upper[w.lower()] += w.isupper()
    return total, upper


def is_kana(ch):
    return "ぁ" <= ch <= "ゖ" or ("ァ" <= ch <= "ヺ" and ch not in "ヵヶ") or ch == "ー"


def runs_of(surface):
    """The runs of a part of a sentence that are not kana or symbols, in order (what anchor_pattern groups), each with
    whether written kana pin its reading down: kana or the end of the part right after it, and kana between it and
    the run before. anchor_pattern's groups and symbol gaps are lazy, so next to a symbol or another run the split is
    a guess: e—mail{イーメール} read e as イ and mail as ーメール, and Gmail、{ジーメール} read Gmail as ジ."""
    spans, start = [], None
    for i, ch in enumerate(surface + " "):
        if is_kana(ch) or is_symbol(ch) or ch.isspace():
            if start is not None:
                spans.append((start, i))
            start = None
        elif start is None:
            start = i
    runs = []
    for k, (s, e) in enumerate(spans):
        after = surface[e:].lstrip()
        before = surface[spans[k - 1][1]:s] if k else ""
        pinned = (not after or is_kana(after[0])) and (k == 0 or any(is_kana(c) for c in before))
        runs.append((surface[s:e], pinned))
    return runs


def llm_readings(dataset):
    """English words of four or more letters in the training labels -> Counter of the readings given."""
    found = collections.defaultdict(collections.Counter)
    with open(dataset, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r["split"] != "train":
                continue
            label = unicodedata.normalize("NFKC", r["label"])
            if not WORD.search(label):
                continue
            for surface, reading in PAIR.findall(label):
                surface = surface.lstrip("/_ ")
                reading = reading.replace("'", "").replace("？", "")
                if "|" in reading or not WORD.search(surface):
                    continue
                m = re.fullmatch(anchor_pattern(surface, groups=True), reading)
                runs = runs_of(surface)
                if m is None or (m.lastindex or 0) != len(runs):
                    continue
                for k, (run, pinned) in enumerate(runs, 1):
                    if pinned and re.fullmatch(r"[A-Za-z]{4,}", run):
                        found[run.lower()][m.group(k)] += 1
    return found


def haqumei_reading(word):
    reading = safe_reading(word)
    if not reading:
        return None
    reading = reading.translate(MARKS)
    try:
        moras_of(reading)
    except ValueError:
        return None
    return reading


def build(parts, dataset, out, workers=8):
    """Wikipedia sentences (part-XX.txt.gz) and the synthetic data -> the dictionary file ``out``. -> counts of the
    words kept and left out."""
    with Pool(workers) as pool:
        counted = pool.map(count, parts)
    total, upper = collections.Counter(), collections.Counter()
    for t, u in counted:
        total.update(t)
        upper.update(u)
    ranked = [w for w, _ in total.most_common() if not ROMAN.match(w)][:TOP]
    llm = llm_readings(dataset)
    checked = load_dictionary(CHECKED)
    words, kinds = {}, collections.Counter()
    for word in ranked:
        if len(word) < 4:
            kinds["three letters or fewer"] += 1
            continue
        if upper[word] >= 0.8 * total[word]:
            kinds["abbreviation"] += 1
            continue
        if word in checked:
            reading, source = checked[word], "checked"
        elif word in llm:
            reading, source = llm[word].most_common(1)[0][0], "llm"
        else:
            reading, source = haqumei_reading(word), "haqumei"
        if not reading:
            kinds["cannot read"] += 1
            continue
        kinds[source] += 1
        words[word] = reading
    for word, readings in llm.items():
        if word in words or len(word) < 4 or (total[word] and upper[word] >= 0.8 * total[word]):
            continue
        words[word] = checked.get(word, readings.most_common(1)[0][0])
        kinds["checked" if word in checked else "llm, outside the commonest"] += 1
    kinds["checked, not in the dictionary"] = len(checked.keys() - words.keys())
    write_dictionary(out, words)
    return dict(kinds)

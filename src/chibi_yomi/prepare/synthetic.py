"""The synthetic data: sentences whose readings an LLM wrote, as JSON Lines with ``text``, ``label``, ``split`` (train,
valid, eval, number-eval), ``run`` and ``spec``.

A label writes each part of the sentence followed by its reading in braces: 今日は{キョ'ウワ}/いい{イ'イ}/天気ですね
{テ'ンキデスネ}。 Spec v3 also marks the accent and the boundaries (every phrase has exactly one ', at its end when
flat); v3-yomi has readings only. Only the kana of a label are used: the reading head learns them, and the accent
comes from Haqumei where Haqumei's kana are the same, so elsewhere a sentence teaches the reading only. Lines with
``ok`` false, lines whose label breaks the form, and runs in SKIP_RUNS (made again as other runs) are left out.

Each training sentence with English words of four or more letters gets one more copy with their case changed (push,
Push, PUSH; the reading is the same). Words of three letters or fewer (IT and it) and of mixed case (iPhone) stay.

The training sentences with two or more Latin letters in a row also go to synthetic-english.npz, which fine-tuning
shows a second time: the model reads an abbreviation or a short word well only after it has seen it in many sentences.
"""
import json
import random
import re
import unicodedata
from multiprocessing import Pool
from pathlib import Path

from .. import data
from ..text import MARKS, SMALL, moras_of, normalize
from .haqumei import accent_labels, long_labels, safe_reading

SKIP_RUNS = ("gen-pilot", "gen2-check")
CASE_WORD = re.compile(r"[A-Za-z]{4,}")
LATIN = re.compile(r"[A-Za-z]{2,}")


def is_symbol(char):
    # emoji variation selectors, zero-width joiners and keycap marks belong to the symbol before them
    return unicodedata.category(char)[0] in "PSZ" or char in "‍︎️⃣"


def anchor_pattern(surface, groups=False):
    """A part of a sentence -> a regular expression over its reading: written kana must appear in order; any other
    run of characters reads as one or more kana (a capturing group each when ``groups``)."""
    parts, other = [], False
    for char in surface:
        if char.isspace():
            continue
        if "ぁ" <= char <= "ゖ" or ("ァ" <= char <= "ヺ" and char not in "ヵヶ") or char == "ー":
            other = False
            kata = chr(ord(char) + 0x60) if "ぁ" <= char <= "ゖ" else char
            parts.append({"は": "[ワハ]", "へ": "[エヘ]", "を": "[ヲオ]", "ヷ": "(?:ヷ|ヴァ)", "ヸ": "(?:ヸ|ヴィ)",
                          "ヹ": "(?:ヹ|ヴェ)", "ヺ": "(?:ヺ|ヴォ)",
                          # small ぁぃぅぇぉ in speech (そうなんだぁ) lengthen the sound before, so ー or a vowel reads them
                          "ぁ": "[ァアー]", "ぃ": "[ィイー]", "ぅ": "[ゥウー]", "ぇ": "[ェエー]", "ぉ": "[ォオー]"}
                         .get(char, re.escape(kata)))
        elif is_symbol(char):
            other = False
            parts.append(".*?")
        elif not other:
            other = True
            parts.append("(.+?)" if groups else ".+?")
    return "".join(parts)


def label_ok(text, line, spec="v3"):
    """Whether ``line`` is a label of ``text`` in its spec's form, with readings that match the written kana."""
    yomi = spec == "v3-yomi"
    phrases, surface_all, pos = [], [], 0
    while pos < len(line):
        start = line.find("{", pos)
        if start < 0:
            rest = line[pos:]
            surface_all.append(rest)
            if any(not is_symbol(c) for c in rest):
                return False                # a part with no reading
            break
        end = line.find("}", start)
        if end < 0:
            return False
        surface, reading = line[pos:start], line[start + 1:end]
        surface_all.append(surface)
        pos = end + 1
        separator = ""
        if not yomi:                        # in v3-yomi the symbols after a brace belong to the next part
            trail = ""
            while pos < len(line) and line[pos] not in "/_{" and is_symbol(line[pos]):
                trail += line[pos]
                pos += 1
            surface_all.append(trail)
            if pos < len(line) and line[pos] in "/_":
                separator = line[pos]
                pos += 1
            elif pos < len(line):
                return False                # no boundary between phrases
        phrases.append((surface, reading, separator))
    if "".join(surface_all) != text or not phrases or phrases[-1][2]:
        return False
    for index, (surface, reading, _) in enumerate(phrases):
        options = reading.split("|")
        for body in options:
            if yomi:
                if not body or re.search(r"[^ァ-ヺー]", body) or not re.fullmatch(anchor_pattern(surface), body):
                    return False
                continue
            if body.endswith("？"):
                if index != len(phrases) - 1:
                    return False
                body = body[:-1]
            if re.search(r"[^ァ-ヺー']", body) or body.count("'") != 1:
                return False
            at = body.index("'")
            if at == 0 or (at + 1 < len(body) and body[at + 1] in SMALL):
                return False                # ' at the start or in the middle of a mora
            if not re.fullmatch(anchor_pattern(surface), body.replace("'", "")):
                return False
        first = options[0]
        if not yomi and first.endswith("？"):
            first = first[:-1]
        try:
            moras_of(first.replace("'", ""))
            if not yomi:
                moras_of(first[:first.index("'")])
        except ValueError:
            return False
    return True


def label_reading(line):
    """A label -> its reading, the first option of each part, with the marks the label has."""
    out, pos = [], 0
    while True:
        start = line.find("{", pos)
        if start < 0:
            break
        end = line.find("}", start)
        out.append(line[start + 1:end].split("|")[0])
        pos = end + 1
        while pos < len(line) and line[pos] not in "/_{" and is_symbol(line[pos]):
            pos += 1
        if pos < len(line) and line[pos] in "/_":
            out.append(line[pos])
            pos += 1
    return "".join(out)


def lines(path, splits=None):
    """-> [(split, run, text, kana)] of the usable lines."""
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            run = r.get("run", "").split("/")[0]
            if r.get("ok") is False or run in SKIP_RUNS or (splits and r["split"] not in splits):
                continue
            text, labelled = unicodedata.normalize("NFC", r["text"]), unicodedata.normalize("NFC", r["label"])
            if not label_ok(text, labelled, r.get("spec", "v3")):
                continue
            out.append((r["split"], run, text, label_reading(labelled).translate(MARKS)))
    return out


def row(item):
    """(split, run, text, kana) -> (split, (model input, kana, falls, bounds, longs, None))."""
    split, _, text, kana = item
    reading = safe_reading(text)
    labels = accent_labels(reading) if reading else None
    if labels is not None and labels[0] == kana:
        return split, (normalize(text), kana, labels[2], labels[3], long_labels(normalize(text), kana), None)
    return split, (normalize(text), kana, None, None, None, None)


def case_variant(text, rng):
    """``text`` with its English words of four or more letters in another case (lower, Title or UPPER)."""
    def change(m):
        w = m.group()
        if w not in (w.lower(), w.capitalize(), w.upper()):
            return w
        choices = sorted({f for f in (w.lower(), w.capitalize(), w.upper()) if f != w})
        return rng.choice(choices) if choices else w
    return CASE_WORD.sub(change, text)


def with_case_copies(results):
    """[(split, row)] -> {split: rows}, each training sentence with English words of four or more letters followed by
    its case copy."""
    by_split, rng = {}, random.Random(0)
    for split, r in results:
        by_split.setdefault(split, []).append(r)
        if split == "train" and CASE_WORD.search(r[0]):
            changed = case_variant(r[0], rng)
            if changed != r[0]:
                by_split[split].append((changed, *r[1:]))
    return by_split


def write(path, out, workers=8):
    """The synthetic data -> synthetic-<split>.npz in ``out``, and its training sentences with Latin letters ->
    synthetic-english.npz. -> counts of each file."""
    items = lines(path)
    with Pool(workers) as pool:
        results = pool.map(row, items, chunksize=200)
    english = [r for item, r in zip(items, results)
               if item[0] == "train" and LATIN.search(unicodedata.normalize("NFKC", item[2]))]
    files = {f"synthetic-{split}": rows for split, rows in with_case_copies(results).items()}
    files["synthetic-english"] = with_case_copies(english).get("train", [])
    counts = {}
    for name, rows in files.items():
        kept = data.save(Path(out) / f"{name}.npz", rows)
        counts[name] = {"kept": kept, "of": len(rows), "with accent": sum(r[2] is not None for r in rows)}
    return counts

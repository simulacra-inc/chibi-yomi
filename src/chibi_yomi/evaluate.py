"""Evaluation on the sets of prepare/evalsets.py, for one or more models side by side (and Haqumei, if asked).

Readings are compared as moras of phonemes, with a ウ after an o and an イ after an e made the vowel before them on
both sides (normalized), so that the kana form and the spoken form count as the same.

* JSUT (jsut-label, hand-made): sentences whose reading matches, and, on the sentences every system reads right, the
  accent type (the highs and lows) of the phrases that every system and jsut-label split the same way.
* JKYB: the target kanji read as one of its natural readings.
* Common Voice: sentences whose reading is one the annotation allows.
* ITA: sentences whose reading matches the pronunciation (イウ and ユウ are the same).
* Synthetic: for each run of the evaluation sentences, sentences whose kana match the LLM's, with long vowels compared
  in the spoken form and the two right ways of reading some numbers (VARIANTS: ジップン and ジュップン, センチ and
  センチメートル, ...) counted as one. Where the set gives the readings accepted for each phrase (readings), any way
  through them counts.
"""
import difflib
import itertools
import json
import math
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path

from .text import MARKS, VOWELS, moras_of, vowel

MAX_PATHS = 4096


# --- Readings as highs and lows -------------------------------------------------------------------------------

def normalized(moras):
    """Moras with a ウ after an o and an イ after an e said as the vowel before them, so that the kana form
    (トウキョウ) and the spoken form (トーキョー) compare equal."""
    out = []
    for mora in moras:
        if out and len(mora) == 1 and mora[0] in ("u", "i"):
            before = vowel(out[-1])
            if (before, mora[0]) in (("o", "u"), ("e", "i")):
                mora = (before,)
        out.append(mora)
    return out


@dataclass
class Analysis:
    moras: list            # tuples of phonemes
    pitch: list            # "H" or "L" for each mora
    breaks: dict           # index of the mora a boundary follows -> "/" or "_"
    final: str = ""        # "?" or ""


def tokyo_pitch(count, nucleus):
    """Highs and lows of a phrase of ``count`` moras whose pitch falls after mora ``nucleus`` (0: flat)."""
    if nucleus == 1:
        return ["H"] + ["L"] * (count - 1)
    pitch = ["L"] + ["H"] * (count - 1)
    if nucleus:
        pitch = pitch[:nucleus] + ["L"] * (count - nucleus)
    return pitch


def analysis_of(reading):
    """A reading -> Analysis, or None if it cannot be read. Within a phrase odaka and flat have the same highs and
    lows, so a ' at the end of a phrase is read as flat."""
    final = ""
    if reading.endswith("？"):
        final, reading = "?", reading[:-1]
    reading = reading.replace("？", "")
    phrases, phrase = [], ""
    for ch in reading:
        if ch in "/_":
            phrases.append((phrase, ch))
            phrase = ""
        else:
            phrase += ch
    phrases.append((phrase, ""))
    moras, pitch, breaks = [], [], {}
    for text, separator in phrases:
        plain = text.replace("'", "")
        if not plain:
            continue
        at = text.find("'")
        try:
            phrase_moras = moras_of(plain)
            nucleus = len(moras_of(text[:at])) if at > 0 else len(phrase_moras)
        except ValueError:
            return None
        if nucleus >= len(phrase_moras):
            nucleus = 0
        moras += phrase_moras
        pitch += tokyo_pitch(len(phrase_moras), nucleus)
        if separator:
            breaks[len(moras) - 1] = separator
    if not moras:
        return None
    breaks.pop(len(moras) - 1, None)
    return Analysis(moras, pitch, breaks, final)


# --- JSUT ---------------------------------------------------------------------------------------------------------

def jsut_analysis(symbols):
    """jsut-label's e2e symbols -> Analysis."""
    tokens = symbols.split("-")[1:]          # without the leading ^
    moras, pitch, breaks, final, phrase = [], [], {}, "", []

    def close(separator):
        nonlocal phrase
        marks = [t for t in phrase if t in ("[", "]")]
        state = "H" if marks and marks[0] == "]" else "L"
        current = []
        for token in phrase:
            if token == "[":
                state = "H"
            elif token == "]":
                state = "L"
            else:
                phone = token.lower() if token in ("A", "I", "U", "E", "O") else token
                current.append(phone)
                if phone in VOWELS or phone in ("N", "cl"):
                    moras.append(tuple(current))
                    pitch.append(state)
                    current = []
        if current:
            raise ValueError(f"a mora with no vowel: {current}")
        if separator and moras:
            breaks[len(moras) - 1] = separator
        phrase = []

    for token in tokens:
        if token in ("#", "_"):
            close({"#": "/", "_": "_"}[token])
        elif token == "?":
            final = "?"
        elif token == "$":
            close("")
        else:
            if token not in ("[", "]") and final == "?":
                final = ""
            phrase.append(token)
    breaks.pop(len(moras) - 1, None)
    return Analysis(moras, pitch, breaks, final)


def phrases(a):
    out, start = [], 0
    for gap in sorted(a.breaks):
        out.append((start, gap + 1))
        start = gap + 1
    out.append((start, len(a.moras)))
    return out


def same_reading(x, y):
    return x is not None and y is not None and normalized(x.moras) == normalized(y.moras)


def jsut_table(rows, outputs):
    reference = [jsut_analysis(r["symbols"]) for r in rows]
    systems = {name: [analysis_of(o) if o else None for o in out] for name, out in outputs.items()}
    lines = [f"### JSUT（{len(rows)} 文、正解は jsut-label）", ""]
    common = [i for i in range(len(rows)) if all(same_reading(a[i], reference[i]) for a in systems.values())]
    lines += ["| | 読みが一致した文 | アクセント型 |", "|---|---|---|"]
    shared_spans = {}
    for i in common:
        spans = set(phrases(reference[i]))
        for a in systems.values():
            spans &= set(phrases(a[i]))
        shared_spans[i] = spans
    for name, analyses in systems.items():
        reads = sum(same_reading(a, r) for a, r in zip(analyses, reference))
        right = sum(analyses[i].pitch[a:c] == reference[i].pitch[a:c] for i in common for a, c in shared_spans[i])
        lines.append(f"| {name} | {reads} | {right / max(sum(len(s) for s in shared_spans.values()), 1):.1%} |")
    shared = sum(len(s) for s in shared_spans.values())
    lines += ["", f"アクセント型は、すべてのシステムの読みが一致した {len(common)} 文の中で、すべてのシステムと "
                  f"jsut-label の区切りが同じ {shared} 句の高低が一致した割合。", ""]
    return lines


# --- JKYB ---------------------------------------------------------------------------------------------------------

def kana_moras(text):
    return normalized(moras_of(re.sub(r"[^ァ-ヺー]", "", text)))


def region(system, reference, start, end):
    """The part of ``system`` that lines up with reference[start:end]."""
    ops = difflib.SequenceMatcher(None, reference, system, autojunk=False).get_opcodes()
    js = je = None
    for tag, i1, i2, j1, j2 in ops:
        if js is None and i1 <= start < max(i2, i1 + 1):
            js = j1 + (start - i1) if tag == "equal" else j1
        if i1 < end <= i2 or (i1 == i2 == end):
            je = j1 + (end - i1) if tag == "equal" else j2
    return system[js if js is not None else len(system):je if je is not None else len(system)]


def jkyb_right(system, row):
    """Whether the target kanji is read as one of its natural readings."""
    head, rest = row["tagged_yomi"].split("<", 1)
    _, tail = rest.split(">", 1)
    before, after = kana_moras(head), kana_moras(tail)
    for reading in row["readings"]["natural"]:
        reference = normalized(moras_of(re.sub(r"[^ァ-ヺー]", "", head)) + moras_of(reading)
                               + moras_of(re.sub(r"[^ァ-ヺー]", "", tail)))
        start, end = len(before), len(reference) - len(after)
        if region(system, reference, start, end) == reference[start:end]:
            return True
    return False


def jkyb_table(rows, outputs):
    categories = ["on_yomi", "kun_yomi", "joyo_appendix_reading"]
    lines = [f"### JKYB（{len(rows)} 文、対象の漢字を自然な読みで読んだ割合）", "",
             "| | 全体 | 音読み | 訓読み | 付表の語 |", "|---|---|---|---|---|"]
    for name, out in outputs.items():
        right = {c: [] for c in categories}
        for row, o in zip(rows, out):
            a = analysis_of(o) if o else None
            right[row["reading_category"]].append(jkyb_right(normalized(a.moras) if a else [], row))
        every = [r for c in categories for r in right[c]]
        cells = [f"{sum(r) / max(len(r), 1):.1%}" for r in [every] + [right[c] for c in categories]]
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    return lines + [""]


# --- Common Voice and ITA -----------------------------------------------------------------------------------------

def katakana(text):
    text = unicodedata.normalize("NFKC", text)
    return "".join(chr(ord(c) + 0x60) if "ぁ" <= c <= "ゖ" else c for c in text)


def kana_only(text):
    return "".join(c for c in katakana(text) if re.match(r"[ァ-ヺー]", c))


def segment_choices(segment):
    """The mora sequences one segment of a Common Voice annotation can be read as."""
    slots = []
    for piece in segment["pieces"]:
        if piece["readings"]:
            options, readings = [], list(piece["readings"])
            if piece["text"] == "言" and "い" in readings:
                readings.append("ゆ")          # 言う written ユウ is right too
            for reading in readings:
                try:
                    options.append(tuple(moras_of(kana_only(reading))))
                except ValueError:
                    pass
            slots.append(options or [()])
            continue
        kana = kana_only(piece["text"])
        starts = []
        moras = moras_of(kana.replace("ヵ", "カ").replace("ヶ", "ケ"), starts)
        for mora, start in zip(moras, starts):
            options = [(mora,)]
            if kana[start] == "ハ" and mora == ("h", "a"):
                options.append((("w", "a"),))
            elif kana[start] == "ヘ" and mora == ("h", "e"):
                options.append((("e",),))
            elif kana[start] == "イ" and mora == ("i",) and kana[start + 1:start + 2] == "ウ":
                options.append((("y", "u"),))   # いう written ユウ (こういう、という)
            elif kana[start] in "ヵヶ":
                options += [(("k", "a"),), (("g", "a"),)]
            slots.append(options)
    choices = {tuple(m for part in combo for m in part) for combo in itertools.product(*slots)}
    if segment["optional"]:
        choices.add(())
    return list(choices)


def cv_references(row):
    per_segment = [segment_choices(s) for s in row["segments"]]
    count = 1
    for c in per_segment:
        count *= len(c)
    if count > MAX_PATHS:
        return None
    return [list(itertools.chain.from_iterable(combo)) for combo in itertools.product(*per_segment)]


def cv_text(row):
    # nearly every sentence of this release ends with a "." that no training sentence has
    return re.sub(r"\.$", "", unicodedata.normalize("NFC", row["sentence"]))


def cv_table(rows, outputs):
    refs = [cv_references(r) for r in rows]
    usable = [i for i, r in enumerate(refs) if r]
    lines = [f"### Common Voice（{len(usable)} 文、注釈は LLM）", "", "| | 読みが一致した文 |", "|---|---|"]
    for name, out in outputs.items():
        exact = 0
        for i in usable:
            a = analysis_of(out[i]) if out[i] else None
            exact += a is not None and any(normalized(a.moras) == normalized(ref) for ref in refs[i])
        lines.append(f"| {name} | {exact / len(usable):.1%} |")
    return lines + [""]


def iu(moras):
    out = list(moras)
    for k in range(len(out) - 1):
        if out[k] == ("i",) and out[k + 1] == ("u",):
            out[k] = ("y", "u")
    return out


def ita_table(rows, outputs):
    refs = [iu(normalized(moras_of(kana_only(r["kana"]).replace("ンー", "ンン")))) for r in rows]
    lines = [f"### ITA（{len(rows)} 文、人が付けた発音）", "", "| | 読みが一致した文 |", "|---|---|"]
    for name, out in outputs.items():
        analyses = [analysis_of(o) if o else None for o in out]
        exact = sum(a is not None and iu(normalized(a.moras)) == ref for a, ref in zip(analyses, refs))
        lines.append(f"| {name} | {exact / len(rows):.1%} |")
    return lines + [""]


# --- Synthetic ----------------------------------------------------------------------------------------------------

# Numbers and symbols that can be read two ways, both right, where the LLM wrote one way in some sentences and the
# other way in others (10分 is ジュップン in 149 training sentences and ジップン in 116). Each rule is a pattern the
# NFKC text must contain and substitutions made on both the LLM's kana and the system's, so that the two ways become
# one. The kana are in the spoken form first (see spoken), so the rules write long vowels as ー.
RANGE_UNIT = r"(イッ|ハッ|ロッ|ジュッ)?(?:センチ|ミリ|キロ|ギガ|メガ|ド|フン|プン|パーセント|エン|ドル)(?:メートル|グラム|バイト)?カラ"
IN_FULL = {"イッ": "イチ", "ハッ": "ハチ", "ロッ": "ロク", "ジュッ": "ジュー"}   # イッセンチカラ -> イチカラ


def without_first_unit(match):
    return IN_FULL.get(match.group(1), "") + "カラ"


VARIANTS = [
    (r"\dcm", [("センチメートル", "センチ")]),                     # 3cm: センチ, センチメートル
    (r"\dmm", [("ミリメートル", "ミリ")]),
    (r"\dkm", [("キロメートル", "キロ")]),
    (r"\dkg", [("キログラム", "キロ")]),
    (r"\([月火水木金土日]\)", [(r"(ゲツ|カ|スイ|モク|キン|ド|ニチ)ヨービ", r"\1")]),  # 9/11(土): ド, ドヨービ
    (r"〒", [("ユービンバンゴー", "ユービン"), ("ノ", "")]),       # 〒530-0001: the hyphen read ノ or not
    (r"\d0", [("ジッ", "ジュッ")]),                                # 10分: ジップン, ジュップン
    (r"7", [("シチ", "ナナ")]),
    (r"8", [("ハッ", "ハチ")]),                                    # 38kg: サンジューハッキロ, サンジューハチキロ
    (r"0", [("レー", "ゼロ")]),                                    # 0.7: レーテンナナ, ゼロテンナナ
    (r"4", [("ヨンプン", "ヨンフン"), ("ヨンパク", "ヨンハク")]),
    (r"\d", [("ゴー", "ゴ"), ("ニー", "ニ")]),                    # 5.6: ゴーテンロク, ゴテンロク
    (r"\d-\d", [("タイ", "")]),                                    # 3-0: サンタイゼロ, サンゼロ
    (r"\d[〜~]\d", [(RANGE_UNIT, without_first_unit)]),             # 2〜5GB: the unit after both numbers or the last
]


def spoken(kana):
    """Kana with each mora that only lengthens the vowel before it written ー (トウキョウ, トオシ -> トーキョー, トーシ),
    the form that text.normalized compares in."""
    starts = []
    phones = moras_of(kana, starts)
    out = []
    for j, (start, end) in enumerate(zip(starts, starts[1:] + [len(kana)])):
        m = phones[j]
        if j and len(m) == 1 and m[0] in VOWELS and (vowel(phones[j - 1]), m[0]) in (
                ("a", "a"), ("i", "i"), ("u", "u"), ("e", "e"), ("o", "o"), ("o", "u"), ("e", "i")):
            out.append("ー")
        else:
            out.append(kana[start:end])
    return "".join(out)


def adjacent_range(text):
    """2〜3, 6〜7月: two digits in a row read with カラ or without (ニサン, ニカラサン)."""
    return any(int(b) == int(a) + 1 for a, b in re.findall(r"(?<!\d)(\d)[〜~](\d)(?!\d)", text))


def synthetic_reading(text, kana):
    """The reading the synthetic table compares: spoken, with the readings of VARIANTS made one. None if ``kana``
    is not kana."""
    try:
        kana = spoken(kana)
    except ValueError:
        return None
    text = unicodedata.normalize("NFKC", text)
    for pattern, substitutions in VARIANTS:
        if re.search(pattern, text):
            for old, new in substitutions:
                kana = re.sub(old, new, kana)
    if adjacent_range(text):
        kana = kana.replace("カラ", "")
    return kana


def synthetic_references(row):
    """The readings of a synthetic row that count as right, as synthetic_reading writes them: each way through the
    readings accepted for its phrases, or the LLM's kana where the set gives none (or more ways than MAX_PATHS)."""
    phrases = row.get("readings")
    ways = [row["kana"]]
    if phrases and math.prod(len(p) for p in phrases) <= MAX_PATHS:
        ways = ["".join(way) for way in itertools.product(*phrases)]
    return {synthetic_reading(row["text"], kana) for kana in ways} - {None}


def synthetic_table(rows, outputs):
    groups = sorted({(r["split"], r["run"]) for r in rows})
    lines = ["### 合成データの評価用（LLM の仮名と文の読みが一致した割合。長音は発音の形で比べ、どちらも正しい数の"
             "読み方の揺れは同じとみなす。句ごとに認める読みがある文は、そのどれでもよい）", "",
             "| | " + " | ".join(f"{run}（{split}、{sum(r['run'] == run and r['split'] == split for r in rows)}）"
                                for split, run in groups) + " |",
             "|---|" + "---|" * len(groups)]
    references = [synthetic_references(r) for r in rows]
    for name, out in outputs.items():
        cells = []
        for split, run in groups:
            items = [(o, r, ref) for o, r, ref in zip(out, rows, references) if r["run"] == run and r["split"] == split]
            right = sum(o is not None and synthetic_reading(r["text"], o.translate(MARKS)) in ref
                        for o, r, ref in items)
            cells.append(f"{right / len(items):.1%}")
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    return lines + [""]


# --- Running ------------------------------------------------------------------------------------------------------

TEXT = {"jsut": lambda r: r["text"], "jkyb": lambda r: r["text"], "cv": cv_text, "ita": lambda r: r["text"],
        "synthetic": lambda r: r["text"]}
TABLES = {"jsut": jsut_table, "jkyb": jkyb_table, "cv": cv_table, "ita": ita_table, "synthetic": synthetic_table}


def run(sets_dir, readers, haqumei=False):
    """``readers``: name -> infer.Reader. -> markdown lines."""
    from .prepare.haqumei import safe_reading
    lines = []
    for name in TABLES:
        path = Path(sets_dir) / f"{name}.jsonl"
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        texts = [TEXT[name](r) for r in rows]
        outputs = {label: [o[1] for o in reader.read_tokens(texts)] for label, reader in readers.items()}
        if haqumei:
            outputs["Haqumei"] = [safe_reading(t) for t in texts]
        lines += TABLES[name](rows, outputs)
    return lines

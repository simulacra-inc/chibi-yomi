"""The evaluation sets, gathered from their sources into one folder of JSON Lines files.

* jsut.jsonl: 1,000 sentences of JSUT basic5000 (chosen with a fixed seed) with jsut-label's hand-made symbols
  (e2e_symbol/phoneme.yaml): readings, highs and lows, phrase boundaries. jsut-label: github.com/sarulab-speech/jsut-label
* jkyb.jsonl: JKYB-Parakeet, 13,536 sentences each with a target kanji and its accepted readings (MIT).
* cv.jsonl: Common Voice 8.0 ja test, 4,483 sentences, with the readings an LLM allowed for each run of kanji, digits
  and letters (huggingface.co/datasets/sakasegawa/common-voice-ja-accepted-spellings, CC0).
* ita.jsonl: the ITA corpus, 424 sentences with their pronunciation (public domain).
* synthetic.jsonl: the evaluation sentences of the synthetic data (splits eval and number-eval), with the LLM's kana,
  and, where a file of accepted readings has the sentence, the readings accepted for each of its phrases (readings:
  a list of kana for each phrase, in order): an LLM listed every reading in use of the phrases with Latin letters.
* exclude.txt: every sentence of JSUT basic5000, JKYB, Common Voice test and ITA, to keep them out of Wikipedia.
"""
import json
import random
import re
import unicodedata
from pathlib import Path

from .synthetic import lines

JSUT_SEED, JSUT_COUNT = 20261119, 1000


def jsut(label_dir):
    """-> (the chosen rows, all 5,000 sentences)."""
    label_dir = Path(label_dir)
    texts, symbols, key = {}, {}, None
    for line in (label_dir / "text_kana/basic5000.yaml").read_text(encoding="utf-8").splitlines():
        if line.startswith("BASIC5000_"):
            key = line.rstrip(":")
        elif line.strip().startswith("text_level0:"):
            texts[key] = line.split(":", 1)[1].strip()
    for line in (label_dir / "e2e_symbol/phoneme.yaml").read_text(encoding="utf-8").splitlines():
        if line.startswith("BASIC5000_"):
            name, value = line.split(":", 1)
            symbols[name] = value.strip()
    chosen = sorted(random.Random(JSUT_SEED).sample(sorted(texts), JSUT_COUNT))
    rows = [{"id": k, "text": unicodedata.normalize("NFC", texts[k]), "symbols": symbols[k]} for k in chosen]
    return rows, list(texts.values())


def ita(corpus_dir):
    rows = []
    for name in ("emotion_transcript_ruby_utf8.txt", "recitation_transcript_ruby_utf8.txt"):
        for line in (Path(corpus_dir) / name).read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            ident, rest = line.split(":", 1)
            ruby, kana = rest.rsplit(",", 1)
            rows.append({"id": ident, "text": re.sub(r"\([^)]*\)", "", unicodedata.normalize("NFC", ruby)),
                         "kana": kana})
    return rows


def jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def build(out, jsut_label, jkyb, cv, ita_corpus, dataset, accepted=None):
    """Write the sets to ``out``. ``jkyb`` and ``cv`` are the JSON Lines files (common_kanji_source.jsonl and
    8.0/test.jsonl); ``jsut_label`` and ``ita_corpus`` are folders; ``dataset`` is the synthetic data and ``accepted``
    the accepted readings of its sentences ({"text", "phrases": [{"text", "kana": [readings]}]} a line), if any."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    jsut_rows, jsut_all = jsut(jsut_label)
    jkyb_rows = jsonl(jkyb)
    cv_rows = jsonl(cv)
    ita_rows = ita(ita_corpus)
    readings = {r["text"]: [p["kana"] for p in r["phrases"]] for r in jsonl(accepted)} if accepted else {}
    synthetic = [{"split": s, "run": run, "text": t, "kana": k} | ({"readings": readings[t]} if t in readings else {})
                 for s, run, t, k in lines(dataset, splits={"eval", "number-eval"})]
    sets = {"jsut": jsut_rows, "jkyb": jkyb_rows, "cv": cv_rows, "ita": ita_rows, "synthetic": synthetic}
    for name, rows in sets.items():
        with open(out / f"{name}.jsonl", "w", encoding="utf-8") as f:
            f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    excluded = jsut_all + [r["text"] for r in jkyb_rows] + [r["sentence"] for r in cv_rows] + \
        [r["text"] for r in ita_rows]
    (out / "exclude.txt").write_text("".join(t.replace("\n", " ") + "\n" for t in excluded), encoding="utf-8")
    return {name: len(rows) for name, rows in sets.items()} | {"exclude": len(excluded)}

"""Sentences of Japanese Wikipedia, labelled by Haqumei, for pretraining.

1. ``extract``: from each parquet file of wikimedia/wikipedia (20231101.ja), split paragraphs into sentences at
   。！？ (not inside brackets) and drop round brackets and what is in them (mostly readings and foreign spellings).
   Keep sentences of 6 to 150 characters that have hiragana, are at least 60 % kana and kanji, at most 20 % Latin
   letters, and have no Hangul, Cyrillic, Greek, Hebrew, Arabic or Thai. Drop sentences that are the same as, or
   near, an evaluation sentence: near means half of the 8-character runs of either one are in the other (after
   removing spaces and punctuation).
2. ``dedupe``: keep the first of sentences that are the same after that normalization, over all files.
3. ``label``: label each sentence with Haqumei (haqumei.label). One in 10,000 sentences (by hash) goes to
   validation; the rest keep their shard (0-15) so that part of a file can be used.
"""
import gzip
import hashlib
import re
import unicodedata
from collections import Counter, defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from .. import data
from .haqumei import label

GRAM = 8
OPEN, CLOSE = "「『（(［[【〔《〈", "」』）)］]】〕》〉"
PAREN = re.compile(r"（[^（）]*）|\([^()]*\)")
HIRAGANA = re.compile(r"[ぁ-ゖ]")
JAPANESE = re.compile(r"[ぁ-ゖァ-ヺー一-鿿々〆ヵヶ]")
FOREIGN = re.compile(r"[Ͱ-ϿЀ-ӿ֐-ۿ฀-๿ᄀ-ᇿ가-힯]")
LATIN = re.compile(r"[A-Za-zＡ-Ｚａ-ｚ]")
DROP = re.compile(r"[\s、。，．,.!?！？「」『』（）()［］\[\]【】〔〕《》〈〉・…‥―—\-ー〜~:：;；\"'“”‘’]")


def norm(text):
    return DROP.sub("", unicodedata.normalize("NFKC", text))


def grams(text):
    return {text[i:i + GRAM] for i in range(len(text) - GRAM + 1)}


class Excluded:
    """The evaluation sentences, to drop Wikipedia sentences that are the same or near."""

    def __init__(self, sentences):
        self.exact, self.index, self.sizes = set(), defaultdict(list), []
        for k, sentence in enumerate(sentences):
            n = norm(sentence)
            self.exact.add(n)
            g = grams(n)
            self.sizes.append(len(g))
            for x in g:
                self.index[x].append(k)

    def near(self, n):
        if n in self.exact:
            return True
        g = grams(n)
        if not g:
            return False
        hits = Counter()
        for x in g:
            for k in self.index.get(x, ()):
                hits[k] += 1
        return any(c * 2 >= len(g) or c * 2 >= self.sizes[k] for k, c in hits.items())


def sentences_of(paragraph):
    out, depth, start = [], 0, 0
    for i, ch in enumerate(paragraph):
        if ch in OPEN:
            depth += 1
        elif ch in CLOSE:
            depth = max(depth - 1, 0)
        elif ch in "。！？" and depth == 0:
            out.append(paragraph[start:i + 1])
            start = i + 1
    return out          # what does not end with a sentence mark (headings, lists) is dropped


def balanced(text):
    depth = 0
    for ch in text:
        if ch in OPEN:
            depth += 1
        elif ch in CLOSE:
            depth -= 1
            if depth < 0:
                return False
    return depth == 0


def keep(text):
    if any(unicodedata.category(c) in ("Cc", "Cf", "Zl", "Zp") for c in text):
        return False
    if not 6 <= len(text) <= 150 or not HIRAGANA.search(text) or FOREIGN.search(text):
        return False
    if len(JAPANESE.findall(text)) < 0.6 * len(text) or len(LATIN.findall(text)) > 0.2 * len(text):
        return False
    return balanced(text)


def extract(parquet, out, excluded):
    """One parquet file -> out (sentences, gzip, one a line, NFC) and its hashes next to it. -> counts."""
    import pyarrow.parquet as pq
    counts, hashes = Counter(), []
    with gzip.open(out, "wt", encoding="utf-8") as f:
        for batch in pq.ParquetFile(parquet).iter_batches(batch_size=1000, columns=["text"]):
            for article in batch.column("text").to_pylist():
                counts["articles"] += 1
                for paragraph in article.split("\n"):
                    paragraph = PAREN.sub("", PAREN.sub("", unicodedata.normalize("NFC", paragraph.strip())))
                    for sentence in sentences_of(paragraph):
                        sentence = sentence.strip()
                        counts["sentences"] += 1
                        if not keep(sentence):
                            continue
                        n = norm(sentence)
                        if excluded.near(n):
                            counts["near evaluation"] += 1
                            continue
                        counts["kept"] += 1
                        f.write(sentence + "\n")
                        hashes.append(int.from_bytes(hashlib.blake2b(n.encode(), digest_size=8).digest(), "little"))
    np.save(hash_path(out), np.array(hashes, dtype=np.uint64))
    return dict(counts)


def hash_path(part):
    return Path(str(part).removesuffix(".txt.gz") + ".hash.npy")


def dedupe(parts):
    """Keep the first of the sentences that are the same after normalization, over all ``parts``."""
    hashes = [np.load(hash_path(p)) for p in parts]
    every = np.concatenate(hashes)
    _, first = np.unique(every, return_index=True)
    kept = np.zeros(len(every), dtype=bool)
    kept[first] = True
    total, offset = 0, 0
    for p, h in zip(parts, hashes):
        mask = kept[offset:offset + len(h)]
        offset += len(h)
        lines = gzip.open(p, "rt", encoding="utf-8").read().split("\n")[:-1]
        if len(lines) != len(h):
            raise ValueError(f"{p}: {len(lines)} sentences but {len(h)} hashes")
        lines = [line for line, m in zip(lines, mask) if m]
        total += len(lines)
        with gzip.open(p, "wt", encoding="utf-8") as f:
            f.write("".join(line + "\n" for line in lines))
        np.save(hash_path(p), h[mask])
    return len(every), total


def label_part(part, out, workers=8):
    """Sentences (part-XX.txt.gz) -> out (training sentences, with shards) and the validation rows."""
    texts = gzip.open(part, "rt", encoding="utf-8").read().split("\n")[:-1]
    with Pool(workers) as pool:
        labelled = pool.map(label, texts, chunksize=500)
    train, valid = [], []
    for text, row in zip(texts, labelled):
        if row is None:
            continue
        h = data.hashed(text)
        if h >= data.VALID_EDGE:
            valid.append((*row, None))
        else:
            train.append((*row, h % data.SHARDS))
    kept = data.save(out, train)
    return {"sentences": len(texts), "labelled": sum(r is not None for r in labelled), "train": kept}, valid

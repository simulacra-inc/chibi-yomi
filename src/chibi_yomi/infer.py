"""Reading sentences with a checkpoint and, if given, the readings of words, stage by stage:

text -> prepare (NFKC, English words as kana, the spans of other words) -> char_ids -> encode -> kana_log_probs ->
decode_kana (greedy CTC, the spans' kana) -> mora_ids -> accent (falls, boundaries, long vowels) -> tokens (the spans'
accents, the reading with marks) -> text.layer1.
"""
from dataclasses import dataclass

import torch

from . import config as checkpoint
from .model import ChibiYomi, ctc_slots
from .text import LAYOUT, assemble, layer1, normalize, split_moras
from .words import Words, load_dictionary, take_accents, take_kana


@dataclass(frozen=True)
class Reading:
    text: str           # what the model read: NFKC, with units and English words replaced by kana
    tokens: str         # the reading with its marks: キョ'ウワ/イイ/テ'ンキデスネ
    kana: str           # the reading without marks
    long: list          # for each mora, whether it is said as the vowel before it
    symbols: list       # layer 1 (layout ja-l1-1)
    pitch: list         # for each symbol, 0 to 3


class Reader:
    def __init__(self, config, state, device="cpu"):
        if config["layout"] != LAYOUT:
            raise ValueError(f"the checkpoint gives layout {config['layout']}, this code {LAYOUT}")
        self.config = config
        self.device = torch.device(device)
        self.model = ChibiYomi.from_config(config)
        self.model.load_state_dict(state)
        self.model.to(self.device).eval()
        self.chars = {c: i for i, c in enumerate(config["chars"])}
        self.moras = {m: i for i, m in enumerate(config["moras"])}
        self.words = Words({})

    def set_dictionary(self, path):
        """Replace the words with those of a dictionary file -> how many there are."""
        self.words = Words(load_dictionary(path))
        return len(self.words.readings)

    def add_dictionary(self, path):
        """Add the words of a dictionary file, or replace their readings -> how many words there are then."""
        self.words = Words(self.words.readings | load_dictionary(path))
        return len(self.words.readings)

    def add_word(self, word, reading):
        """Add a word, or replace its reading: katakana, and ' after the mora the pitch falls after (フカ'ツ), at the
        start if it does not fall ('サクラ); without ' the accent head decides."""
        self.words = self.words.with_words([(word, reading)])

    def prepare(self, text, words=()):
        """A sentence -> (the text the model reads, the spans of its words). ``words`` [(word, reading)] are added for
        this sentence alone."""
        return (self.words.with_words(words) if words else self.words).find(normalize(text))

    def char_ids(self, texts):
        """Prepared texts -> (B, T) character ids (<unk> for characters not in the table) and the mask."""
        unk = self.chars["<unk>"]
        width = max([1] + [len(t) for t in texts])
        if width > self.config["max_chars"]:
            raise ValueError(f"a sentence of {width} characters is longer than the model's {self.config['max_chars']}")
        ids = torch.zeros(len(texts), width, dtype=torch.long)
        mask = torch.zeros(len(texts), width, dtype=torch.bool)
        for i, t in enumerate(texts):
            ids[i, :len(t)] = torch.tensor([self.chars.get(c, unk) for c in t], dtype=torch.long)
            mask[i, :len(t)] = True
        return ids.to(self.device), mask.to(self.device)

    def encode(self, ids, mask):
        return self.model.encode(ids, mask)

    def kana_log_probs(self, memory, mask):
        """-> (B, T*k, tokens) log-probabilities and the (B, T*k) mask of the slots."""
        return self.model.read(memory, mask)

    def decode_kana(self, log_probs, slots, spans):
        """-> for each sentence, its kana with those of its spans put in, and where each span's are in it."""
        rows = ctc_slots(log_probs, slots, self.config["tokens"])
        return [take_kana([(kana, slot // self.model.k) for kana, slot in row], s) for row, s in zip(rows, spans)]

    def mora_ids(self, kanas):
        """-> (B, U) mora ids (<unk> for moras not in the table), the mask, and the moras of each."""
        unk = self.moras["<unk>"]
        moras = [split_moras(k) for k in kanas]
        width = max([1] + [len(m) for m in moras])
        ids = torch.zeros(len(moras), width, dtype=torch.long)
        mask = torch.zeros(len(moras), width, dtype=torch.bool)
        for i, m in enumerate(moras):
            ids[i, :len(m)] = torch.tensor([self.moras.get(x, unk) for x in m], dtype=torch.long)
            mask[i, :len(m)] = True
        return ids.to(self.device), mask.to(self.device), moras

    def accent(self, mora_ids, mora_mask, memory, mask):
        """-> the logits of (falls, boundaries, long vowels) of each mora."""
        return self.model.accent(mora_ids, mora_mask, memory, mask)

    def tokens(self, moras, spans, places, fall, boundary, long):
        """The moras of one sentence, its spans with where their kana are, and the accent head's logits of its moras ->
        (the reading with its marks, whether each mora is long)."""
        n = len(moras)
        falls, bounds, longs = (head[:n].argmax(-1).tolist() for head in (fall, boundary, long))
        take_accents(moras, spans, places, falls, bounds, longs, self.config["boundaries"])
        return assemble(moras, falls, bounds, self.config["boundaries"]), [bool(v) for v in longs]

    def read(self, text, words=()):
        return self.read_batch([text], words=words)[0]

    def read_batch(self, texts, batch=64, words=()):
        """Sentences -> [Reading], with the readings of ``words`` [(word, reading)] in these sentences alone. Raises
        text.NothingToRead for a sentence whose reading has no kana."""
        return [Reading(t, tokens, kana, long, *layer1(t, tokens, long))
                for t, tokens, kana, long in self.read_tokens(texts, batch, words)]

    def read_tokens(self, texts, batch=64, words=()):
        """Sentences -> [(prepared text, tokens, kana, long)]: the readings without layer 1, for evaluation."""
        dictionary, out = self.words.with_words(words) if words else self.words, []
        with torch.no_grad():
            for start in range(0, len(texts), batch):
                out += self._read([dictionary.find(normalize(t)) for t in texts[start:start + batch]])
        return out

    def _read(self, prepared):
        """[(text, spans)] -> [(text, tokens, kana, long)]"""
        texts, spans = zip(*prepared)
        ids, mask = self.char_ids(texts)
        memory = self.encode(ids, mask)
        kanas, places = zip(*self.decode_kana(*self.kana_log_probs(memory, mask), spans))
        mora_ids, mora_mask, moras = self.mora_ids(kanas)
        heads = [head.cpu() for head in self.accent(mora_ids, mora_mask, memory, mask)]
        out = []
        for i, (text, kana, m) in enumerate(zip(texts, kanas, moras)):
            tokens, long = self.tokens(m, spans[i], places[i], *(head[i] for head in heads))
            out.append((text, tokens, kana, long))
        return out


def load(folder, device="cpu"):
    """A checkpoint folder -> Reader, with no words until set_dictionary, add_dictionary or add_word gives them."""
    return Reader(*checkpoint.read(folder), device)

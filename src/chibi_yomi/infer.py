"""Reading sentences with a checkpoint and, if set, an English word dictionary, stage by stage:

text -> prepare (NFKC, the dictionary's words as kana) -> char_ids -> encode -> kana_log_probs -> decode_kana (greedy CTC)
-> mora_ids -> accent (falls, boundaries, long vowels) -> text.assemble (the reading with marks) -> text.layer1.
"""
from dataclasses import dataclass

import torch

from . import config as checkpoint
from .model import ChibiYomi, ctc_greedy
from .text import LAYOUT, assemble, layer1, normalize, split_moras
from .words import check_word, load_dictionary, substitute


@dataclass(frozen=True)
class Reading:
    text: str           # what the model read: NFKC, with the dictionary's English words replaced by kana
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
        self.words = {}

    def set_dictionary(self, path):
        """Replace the English words with those of a dictionary file -> how many there are."""
        self.words = load_dictionary(path)
        return len(self.words)

    def add_word(self, word, reading):
        """Add an English word of four or more letters, or a phrase of words joined by single spaces, or replace its
        reading; any case of it is replaced."""
        self.words[check_word(word, reading)] = reading

    def prepare(self, text):
        return substitute(normalize(text), self.words)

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

    def decode_kana(self, log_probs, slots):
        return ctc_greedy(log_probs, slots, self.config["tokens"])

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

    def read(self, text):
        return self.read_batch([text])[0]

    def read_batch(self, texts, batch=64):
        """Sentences -> [Reading]. Raises text.NothingToRead for a sentence whose reading has no kana."""
        return [Reading(t, tokens, kana, long, *layer1(t, tokens, long))
                for t, tokens, kana, long in self.read_tokens(texts, batch)]

    def read_tokens(self, texts, batch=64):
        """Sentences -> [(prepared text, tokens, kana, long)]: the readings without layer 1, for evaluation."""
        out = []
        with torch.no_grad():
            for start in range(0, len(texts), batch):
                out += self._read([self.prepare(t) for t in texts[start:start + batch]])
        return out

    def _read(self, texts):
        ids, mask = self.char_ids(texts)
        memory = self.encode(ids, mask)
        kanas = self.decode_kana(*self.kana_log_probs(memory, mask))
        mora_ids, mora_mask, moras = self.mora_ids(kanas)
        fall, boundary, long = self.accent(mora_ids, mora_mask, memory, mask)
        falls, bounds, longs = fall.argmax(-1).cpu(), boundary.argmax(-1).cpu(), long.argmax(-1).cpu()
        out = []
        for i, (text, kana, m) in enumerate(zip(texts, kanas, moras)):
            n = len(m)
            tokens = assemble(m, falls[i, :n].tolist(), bounds[i, :n].tolist(), self.config["boundaries"])
            out.append((text, tokens, kana, [bool(v) for v in longs[i, :n].tolist()]))
        return out


def load(folder, device="cpu"):
    """A checkpoint folder -> Reader, with no English words until set_dictionary or add_word gives them."""
    return Reader(*checkpoint.read(folder), device)

"""A checkpoint: a folder with model.safetensors (float32, under the names model.py gives) and config.json, which holds
the identity, the training data's credits and every constant the computation uses, and nothing else; reading refuses a
missing or unknown key. The English word dictionary is a file of its own (words.load_dictionary)."""
import json
import subprocess
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from .model import NETWORK

FORMAT = 2
MODEL = "chibi-yomi"
REPOSITORY = "https://github.com/simulacra-inc/chibi-yomi"
LICENSE = "Apache-2.0"
IDENTITY = ("format", "model", "name", "version", "license", "source", "data")
TEXT = ("layout", "chars", "tokens", "moras", "boundaries")
KEYS = IDENTITY + NETWORK + TEXT

# The data the released models learned from.
DATA = [
    {"name": "Japanese Wikipedia", "source": "https://huggingface.co/datasets/wikimedia/wikipedia (20231101.ja)",
     "license": "CC BY-SA 4.0", "use": "the sentences of pretraining"},
    {"name": "Haqumei 0.12.4", "source": "https://github.com/o24s/haqumei", "license": "Apache-2.0",
     "use": "the readings and accents of the pretraining sentences and the accents of the synthetic sentences"},
    {"name": "synthetic readings", "source": "not public", "license": "not published",
     "use": "sentences whose readings an LLM wrote, for fine-tuning"},
]


def commit():
    """This repository's commit, with -dirty when the working tree has changes."""
    root = Path(__file__).resolve().parents[2]

    def git(*args):
        return subprocess.run(["git", *args], cwd=root, check=True, capture_output=True, text=True).stdout.strip()

    return git("rev-parse", "HEAD") + ("-dirty" if git("status", "--porcelain") else "")


def check(config):
    missing, unknown = set(KEYS) - set(config), set(config) - set(KEYS)
    if missing or unknown:
        raise ValueError(f"config.json: missing {sorted(missing)}, unknown {sorted(unknown)}")
    if config["format"] != FORMAT or config["model"] != MODEL:
        raise ValueError(f"config.json is {config['model']} format {config['format']}, not {MODEL} format {FORMAT}")
    if config["chars"][:2] != ["<pad>", "<unk>"] or config["moras"][:2] != ["<pad>", "<unk>"]:
        raise ValueError("config.json: the character and mora tables must start with <pad> and <unk>")
    if config["tokens"][0] != "<blank>":
        raise ValueError("config.json: the token table must start with <blank>")


def read(folder):
    """-> (config, state dict)."""
    folder = Path(folder)
    config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    check(config)
    return config, load_file(folder / "model.safetensors")


def write(folder, config, state):
    check(config)
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    tensors = {name: t.detach().to("cpu", torch.float32).contiguous() for name, t in state.items()}
    save_file(tensors, folder / "model.safetensors.tmp")
    (folder / "model.safetensors.tmp").replace(folder / "model.safetensors")
    (folder / "config.json").write_text(json.dumps(config, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")

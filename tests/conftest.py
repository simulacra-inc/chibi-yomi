import pytest
import torch

from chibi_yomi import config as C
from chibi_yomi.model import BASE, ChibiYomi
from chibi_yomi.text import BOUNDARIES, LAYOUT, MORAS, TOKENS

SENTENCES = ["今日はいい天気ですね。", "東京へ行こう！", "3時に会議があります？", "変更をpushしました🙂", "ＡＢＣと漢字"]


def write_untrained(folder, seed=0):
    """An untrained checkpoint with a small character table: enough to check that the code paths agree with each
    other, without trained weights."""
    torch.manual_seed(seed)
    chars = ["<pad>", "<unk>"] + sorted({c for s in SENTENCES for c in s} | set("ABC"))
    config = {"format": C.FORMAT, "model": C.MODEL, "name": "untrained", "version": "test", "license": C.LICENSE,
              "source": {"repository": C.REPOSITORY, "commit": "test"}, "data": [], **BASE, "layout": LAYOUT,
              "chars": chars, "tokens": TOKENS, "moras": MORAS, "boundaries": BOUNDARIES}
    C.write(folder, config, ChibiYomi.from_config(config).state_dict())
    return folder


@pytest.fixture
def sentences():
    return SENTENCES


@pytest.fixture
def untrained():
    return write_untrained


@pytest.fixture(scope="module")
def untrained_folder(tmp_path_factory):
    return write_untrained(tmp_path_factory.mktemp("checkpoint") / "untrained")

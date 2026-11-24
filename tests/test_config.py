import json

import pytest
import torch

import chibi_yomi
from chibi_yomi import config as C
from chibi_yomi.model import ChibiYomi


def test_a_checkpoint_round_trips_its_weights(tmp_path, untrained):
    config, state = C.read(untrained(tmp_path / "a", seed=1))
    torch.manual_seed(1)
    expected = ChibiYomi.from_config(config).state_dict()
    assert expected.keys() == state.keys() and all(torch.equal(expected[k], v) for k, v in state.items())


@pytest.mark.parametrize("change", [lambda c: c.pop("layer_norm_eps"), lambda c: c.update(extra=1),
                                    lambda c: c.update(format=0), lambda c: c.update(layout="ja-l1-0")])
def test_a_config_with_a_missing_unknown_or_other_key_is_refused(tmp_path, untrained, change):
    folder = untrained(tmp_path / "a")
    config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    change(config)
    (folder / "config.json").write_text(json.dumps(config), encoding="utf-8")
    with pytest.raises(ValueError):
        chibi_yomi.load(folder)

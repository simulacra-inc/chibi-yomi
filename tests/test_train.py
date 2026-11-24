import json

import pytest
import torch

import chibi_yomi
from chibi_yomi import config as C
from chibi_yomi import data
from chibi_yomi.train import checkpoint, main

ROWS = [("今日はいい天気", "キョウワイイテンキ", [1, 0, 0, 1, 0, 1, 0, 0], [0, 0, 1, 0, 1, 0, 0, 0], [0] * 8, k % 16)
        for k in range(16)] + [("東京", "トウキョウ", None, None, None, 0)] * 8


@pytest.fixture
def common(tmp_path):
    data.save(tmp_path / "d.npz", ROWS)
    (tmp_path / "chars.json").write_text(json.dumps(["<pad>", "<unk>"] + sorted(set("今日はいい天気東京"))))
    return ["--commit", "test", "--data", str(tmp_path / "d.npz"), "--valid", str(tmp_path / "d.npz"), "--batch", "8",
            "--warmup", "1", "--eval-every", "2"]


def test_a_stopped_run_continues_from_its_last_step(tmp_path, common):
    run = ["--chars", str(tmp_path / "chars.json"), "--out", str(tmp_path / "run"), "--lr", "1e-3", *common]
    main(run + ["--steps", "2"])
    main(run + ["--steps", "4"])
    log = (tmp_path / "run/train.log").read_text()
    assert "continuing from step 2" in log
    assert [line.split()[1] for line in log.splitlines() if line.startswith("step ")] == ["2", "4"]


def test_fine_tuning_starts_from_the_weights_of_init(tmp_path, common):
    main(["--chars", str(tmp_path / "chars.json"), "--out", str(tmp_path / "a"), "--lr", "1e-3", "--steps", "2",
          *common])
    main(["--init", str(tmp_path / "a/last.pt"), "--out", str(tmp_path / "b"), "--lr", "0", "--steps", "2", *common])
    before = torch.load(tmp_path / "a/last.pt", weights_only=True)["state"]
    after = torch.load(tmp_path / "b/last.pt", weights_only=True)["state"]
    assert all(torch.equal(after[k], v) for k, v in before.items())


def test_a_kept_state_becomes_a_checkpoint_that_reads(tmp_path, common):
    main(["--chars", str(tmp_path / "chars.json"), "--out", str(tmp_path / "run"), "--lr", "1e-3", "--steps", "2",
          *common])
    checkpoint(tmp_path / "run/best.pt", tmp_path / "ckpt", "chibi-yomi-test", "2026-11-23")
    config, state = C.read(tmp_path / "ckpt")
    assert (config["name"], config["source"]["commit"], config["source"]["step"]) == ("chibi-yomi-test", "test", 2)
    best = torch.load(tmp_path / "run/best.pt", weights_only=True)["state"]
    assert all(torch.equal(state[k], v) for k, v in best.items())
    chibi_yomi.load(tmp_path / "ckpt").read_tokens(["今日はいい天気"])

"""The fine-tuned mitigator head: batching, padding, a tiny training run and the baselines table.

    python tests/test_mitigator_finetune.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from _harness import run_module  # noqa: E402

from src import mitigator_finetune as F  # noqa: E402


def test_batches_use_every_row_once():
    rows = np.arange(10, 233)
    length = np.arange(300)[::-1]
    out = F.batches(rows, length, np.random.default_rng(0), size=2)
    assert sorted(np.concatenate(out).tolist()) == rows.tolist()
    assert max(len(batch) for batch in out) == 2


def test_padding_is_masked_and_a_multiple_of_eight():
    ids = [np.array([5, 6, 7]), np.arange(1, 10)]
    inputs, mask = F.pad_batch(ids, np.array([0, 1]), pad_id=99)
    assert inputs.shape == mask.shape == (2, 16)
    assert inputs[0, :4].tolist() == [5, 6, 7, 99]
    assert mask.sum(dim=1).tolist() == [3, 9]


def test_a_tiny_model_trains_and_returns_its_best_epoch():
    from transformers import BertConfig, BertModel

    torch.manual_seed(0)
    encoder = BertModel(BertConfig(vocab_size=50, hidden_size=16, num_hidden_layers=1, num_attention_heads=2,
                                   intermediate_size=32, max_position_embeddings=32))
    model = F.Mitigator(encoder)
    rng = np.random.default_rng(0)
    ids = [rng.integers(1, 50, size=int(n)) for n in rng.integers(3, 12, size=12)]
    y = (rng.random((12, len(F.CLASSES))) > 0.5).astype(np.float32)
    y[8], y[9] = 1, 0                     # every class has both values on val
    state, epoch, score = F.fit(model, ids, y, np.arange(8), np.arange(8, 12), 0, rng, epochs=2,
                                accumulate=2, log=lambda line: None)
    assert epoch in (1, 2) and 0 < score <= 1
    assert sorted(state) == ["encoder", "head"]
    assert state["head"]["weight"].shape == (len(F.CLASSES), 16)
    probability = F.predict(model, ids, np.arange(8, 12), 0)
    assert probability.shape == y.shape
    assert not probability[:8].any() and probability[8:].all()


def test_the_comparison_adds_the_always_yes_row():
    y = np.tile(np.array([[1, 1, 1, 1, 1], [0, 0, 0, 0, 0]]), (4, 1))
    split = np.array(["val"] * 4 + ["test"] * 4)
    table = F.comparison(y, split, {"right": y.astype(float)})
    assert table["model"].tolist() == ["right", "right", "always yes", "always yes"]
    right, yes = table.iloc[1], table.iloc[3]
    assert (right["average_precision"], right["auc"], right["f1"]) == (1.0, 1.0, 1.0)
    assert yes["auc"] == 0.5
    assert abs(yes["f1"] - 2 / 3) < 1e-9


if __name__ == "__main__":
    raise SystemExit(run_module(dict(globals()), "mitigator_finetune"))

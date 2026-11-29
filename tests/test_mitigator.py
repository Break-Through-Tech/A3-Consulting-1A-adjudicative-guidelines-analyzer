"""The mitigator head: the embedding loader, the labels and the join.

    python tests/test_mitigator.py
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from _harness import run_module  # noqa: E402

from src import mitigator as M  # noqa: E402

B = "AG ¶ 20(b)"


def _cases(*texts: str) -> pd.DataFrame:
    """Fake F cases whose whole text is the analysis."""
    return pd.DataFrame([
        {
            "source_url": f"url-{number}",
            "full_text": text,
            "guidelines": ["F"],
            "guideline_regime": "sead4",
            "sec_analysis_start": 0,
            "sec_analysis_end": len(text),
        }
        for number, text in enumerate(texts)
    ])


def _fake_npz(folder: str, **arrays) -> Path:
    path = Path(folder) / "fake.npz"
    np.savez(path, **arrays)
    return path


def _set_classes(row: pd.Series) -> list[str]:
    return [code for code in M.CLASSES if row[code]]


def test_the_loader_reads_a_fake_file():
    vectors = np.arange(6, dtype=np.float16).reshape(2, 3)
    with tempfile.TemporaryDirectory() as folder:
        path = _fake_npz(folder, source_url=np.array(["u1", "u2"]), split=np.array(["train", "val"]),
                         embedding=vectors)
        index, embedding = M.load_embeddings(path)
    assert index["source_url"].tolist() == ["u1", "u2"]
    assert index["split"].tolist() == ["train", "val"]
    assert embedding.dtype == np.float32
    assert np.array_equal(embedding, vectors.astype(np.float32))


def test_the_loader_rejects_a_file_with_no_embedding():
    with tempfile.TemporaryDirectory() as folder:
        path = _fake_npz(folder, source_url=np.array(["u1"]), split=np.array(["train"]))
        try:
            M.load_embeddings(path)
        except ValueError as error:
            assert "embedding" in str(error)
        else:
            raise AssertionError("a file with no embedding array was accepted")


def test_a_sead4_hit_and_a_directive_hit_both_set_20b():
    labels, counts = M.mitigator_labels(_cases(
        "I find that AG ¶ 20(b) applies.",
        "Mitigating condition E2.A6.1.3.3 applies.",
    ))
    assert [_set_classes(row) for _, row in labels.iterrows()] == [[B], [B]]
    assert counts["dropped_no_citation"] == 0


def test_a_20f_hit_sets_no_class():
    labels, counts = M.mitigator_labels(_cases("I find that AG ¶ 20(f) applies."))
    assert len(labels) == 1
    assert _set_classes(labels.iloc[0]) == []
    assert counts["AG ¶ 20(f)"] == 1 and counts["AG ¶ 20(g)"] == 0


def test_a_disqualifier_hit_sets_no_class():
    labels, _ = M.mitigator_labels(_cases("I find that AG ¶ 19(b) applies."))
    assert len(labels) == 1
    assert _set_classes(labels.iloc[0]) == []
    # The kind decides, even for a hit that carries a mitigator code.
    assert M.case_codes([{"code": B, "kind": "disqualifier"}]) == set()


def test_a_case_with_no_citation_is_dropped_and_counted():
    labels, counts = M.mitigator_labels(_cases(
        "Applicant has repaid the debts.",
        "I find that AG ¶ 20(b) applies.",
    ))
    assert labels["source_url"].tolist() == ["url-1"]
    assert (counts["cases"], counts["dropped_no_citation"]) == (2, 1)


def test_a_case_with_no_embedding_is_dropped_and_counted():
    labels = pd.DataFrame({"source_url": ["u1", "missing", "u3"]})
    # The file order differs from the label order, so a join by position fails.
    index = pd.DataFrame({"source_url": ["u3", "other", "u1"], "split": ["test", "val", "train"]})
    embedding = np.array([[3.0], [9.0], [1.0]], dtype=np.float32)
    cases, vectors, dropped = M.join(labels, index, embedding)
    assert dropped == 1
    assert cases["source_url"].tolist() == ["u1", "u3"]
    assert cases["split"].tolist() == ["train", "test"]
    assert vectors.ravel().tolist() == [1.0, 3.0]


if __name__ == "__main__":
    raise SystemExit(run_module(dict(globals()), "mitigator"))

"""Read the cached analyzer documents the Streamlit page displays.

The ten demo cases already have heads, conditions, precedents and a rationale.
This module only loads and formats them. It does not call a model.
"""
from __future__ import annotations

import html
import json
from pathlib import Path

from src.dataset import load_cases

DEMO_DIR = Path(__file__).resolve().parents[1] / "results" / "demo"
CONTEXT = 300


def load_index(directory: Path | None = None) -> dict:
    folder = directory or DEMO_DIR
    return json.loads((folder / "index.json").read_text(encoding="utf-8"))


def load_documents(directory: Path | None = None) -> list[dict]:
    """The ten cached documents, in case-number order."""
    folder = directory or DEMO_DIR
    index = load_index(folder)
    documents = []
    for name in index["by_url"].values():
        documents.append(json.loads((folder / name).read_text(encoding="utf-8")))
    documents.sort(key=lambda doc: doc["case"]["case_number"])
    return documents


def case_texts(urls: list[str]) -> dict[str, str]:
    """full_text for the cached cases, keyed by source_url."""
    wanted = set(urls)
    frame = load_cases(pool=False, columns=["source_url", "full_text"])
    found = {}
    for url, text in zip(frame["source_url"], frame["full_text"]):
        if url in wanted:
            found[url] = text or ""
    missing = wanted - found.keys()
    if missing:
        raise KeyError(f"cached cases missing from the dataset: {sorted(missing)}")
    return found


def guidelines_to_show(document: dict, show_all: bool = False) -> list[dict]:
    """Guidelines at issue, or all 13 when the reader asks for them."""
    rows = document["guidelines"]
    if show_all:
        return list(rows)
    return [row for row in rows if row["status"] != "NOT_AT_ISSUE"]


def confidence(guideline: dict) -> float | None:
    """The calibrated probability for the predicted direction.

    FOR uses p_for and AGAINST uses p_against. A guideline that is not at
    issue has no direction confidence.
    """
    if guideline["status"] == "FOR":
        return float(guideline["p_for"])
    if guideline["status"] == "AGAINST":
        return float(guideline["p_against"])
    return None


def precedent_label(rank: int, score: float) -> str:
    """Rank and reciprocal-rank-fusion score.

    Hybrid retrieval returns a small rank-fusion score, such as 0.033. It is
    not a similarity and it is not a probability, so it is never shown as a
    percentage.
    """
    return f"Rank {rank}. Rank-fusion score {score:.3f}."


def highlight(full_text: str, start: int, end: int, window: int = CONTEXT) -> str:
    """About `window` characters on each side of the quote, with the quote marked.

    The source is escaped before the mark is added, so a quote cannot become HTML.
    """
    left = max(0, start - window)
    right = min(len(full_text), end + window)
    before = html.escape(full_text[left:start])
    quoted = html.escape(full_text[start:end])
    after = html.escape(full_text[end:right])
    return f"{before}<mark>{quoted}</mark>{after}"

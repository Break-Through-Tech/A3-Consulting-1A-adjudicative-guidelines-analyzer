"""Read the cached analyzer documents the Streamlit page displays.

The ten demo cases already have heads, conditions, precedents and a rationale.
This module only loads and formats them. It does not call a model.
"""
from __future__ import annotations

import html
import json
import re
from pathlib import Path

from src.dataset import load_cases

DEMO_DIR = Path(__file__).resolve().parents[1] / "results" / "demo"
CONTEXT = 300
MINIMUM = 200
_CLOSERS = ".?!:;"
# A sentence ends at a closer followed by space and a capital or an opening quote,
# so "¶19.b. (indebtedness" and "No. 14" are not sentence ends.
_SENTENCE_BREAK = re.compile(r'[.?!;:]\s+(?=[A-Z"“])')
_SPACE = re.compile(r"\s+")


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


def chance_at_issue(guideline: dict) -> float:
    """Probability the heads put this guideline at issue: p(for) plus p(against)."""
    return float(guideline["p_for"]) + float(guideline["p_against"])


def guidelines_for_codes(rows: list[dict], codes: list[str]) -> list[dict]:
    """Keep rows whose letter is in `codes`. An empty selection keeps nothing."""
    wanted = set(codes)
    return [row for row in rows if row["code"] in wanted]


def guideline_visual_rows(rows: list[dict]) -> list[dict]:
    """One chart row per guideline: chance at issue, the cutoff, and both directions."""
    visual = []
    for row in rows:
        visual.append({
            "guideline": row["code"],
            "name": row["name"],
            "status": row["status"],
            "tier": row["tier"],
            "chance_at_issue": chance_at_issue(row),
            "threshold": float(row["at_issue_threshold"]),
            "p_for": float(row["p_for"]),
            "p_against": float(row["p_against"]),
        })
    return visual


def confidence(guideline: dict) -> float | None:
    """The head's probability for the predicted direction.

    FOR uses p_for and AGAINST uses p_against. A guideline that is not at
    issue has no direction confidence. ModernBERT probabilities are
    temperature calibrated. The TF-IDF fallback heads' probabilities are not,
    and the page says so.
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


def _breaks(text: str, lo: int, hi: int):
    """Sentence breaks that start in text[lo:hi]. The search runs a little past hi
    so a break right at the edge can still see the capital that follows it."""
    for found in _SENTENCE_BREAK.finditer(text, lo, min(len(text), hi + 50)):
        if found.start() >= hi:
            return
        yield found


def _sentence_start(text: str, lo: int, hi: int) -> int:
    """The first sentence start in text[lo:hi], else the first word start, else hi."""
    for found in _breaks(text, lo, hi):
        return min(found.end(), hi)
    space = _SPACE.search(text, lo, hi)
    return space.end() if space else hi


def _sentence_end(text: str, lo: int, hi: int) -> int:
    """The last sentence end in text[lo:hi], else the last word end, else lo."""
    ends = [m.start() + 1 for m in _breaks(text, lo, hi)]
    if hi == len(text) and text[lo:hi].rstrip()[-1:] in _CLOSERS:
        ends.append(len(text[:hi].rstrip()))
    if ends:
        return ends[-1]
    spaces = [m.start() for m in _SPACE.finditer(text, lo, hi)]
    return spaces[-1] if spaces else lo


def _opens_sentence(text: str, i: int) -> bool:
    before = text[:i].rstrip()
    return not before or before[-1] in _CLOSERS


def _closes_sentence(text: str, i: int) -> bool:
    return i >= len(text.rstrip()) or text[:i].rstrip()[-1:] in _CLOSERS


def _shown(text: str) -> str:
    """Escaped, with PDF line breaks and page-break runs read as single spaces."""
    return html.escape(_SPACE.sub(" ", text))


def condition_snippet(full_text: str, condition: dict, window: int = CONTEXT, minimum: int = MINIMUM) -> str:
    """The condition's sentence with the quote marked, as HTML.

    The sentence is the stored `context` span. A list item starts with the
    stored `lead_in`, the sentence that opens the list. A sentence shorter than
    `minimum` characters gets up to `window` characters of whole neighbouring
    sentences on each side. A cut never falls inside a word. An ellipsis marks
    a cut inside a sentence, and the gap between a lead-in and its list item.
    The source is escaped before the mark is added, so a
    quote cannot become HTML.
    """
    context = condition["context"]
    q_start, q_end = condition["start"], condition["end"]
    start, end = min(context["start"], q_start), max(context["end"], q_end)
    if end - start < minimum:
        start = _sentence_start(full_text, max(0, start - window), start)
        end = _sentence_end(full_text, end, min(len(full_text), end + window))
    parts = []
    lead = condition.get("lead_in")
    if lead and lead["end"] <= start:
        if not _opens_sentence(full_text, lead["start"]):
            parts.append("…")
        parts.append(_shown(lead["text"]))
        if full_text[lead["end"]:start].strip():
            parts.append("…")
    elif not _opens_sentence(full_text, start):
        parts.append("…")
    parts.append(
        f"{_shown(full_text[start:q_start])}<mark>{_shown(full_text[q_start:q_end])}</mark>"
        f"{_shown(full_text[q_end:end])}"
    )
    if not _closes_sentence(full_text, end):
        parts.append("…")
    return " ".join(part.strip() for part in parts if part.strip())


def grouped_conditions(document: dict) -> list[tuple[dict, list[dict]]]:
    """(first condition, every condition with that code), in the order the codes first appear."""
    groups: dict[str, list[dict]] = {}
    for item in document["conditions"]:
        groups.setdefault(item["code"], []).append(item)
    return [(items[0], items) for items in groups.values()]

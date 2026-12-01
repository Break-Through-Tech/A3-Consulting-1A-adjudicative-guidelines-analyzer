"""FCRA authorities appear only for a credit-report AG ¶ 19(c) finding.

    python tests/test_authorities.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from _harness import run_module

from src.authorities import AG_19C, DIRECTIVE_19C, authorities_for

FACTS = (
    "FINDINGS OF FACT\n"
    "The applicant's credit report lists delinquent accounts.\n"
    "\nPOLICIES\n"
)


def _condition(code: str, cited_as: str | None = None) -> dict:
    return {"code": code, "cited_as": cited_as}


def _doc(*conditions: dict) -> dict:
    return {"conditions": list(conditions)}


def test_a_credit_report_history_of_missed_obligations_surfaces_the_fcra():
    found = authorities_for(_doc(_condition(AG_19C)), FACTS)
    assert len(found) == 1
    assert found[0]["citation"] == "15 U.S.C. § 1681"
    topics = {section["citation"]: section["topic"] for section in found[0]["sections"]}
    assert topics["15 U.S.C. § 1681b"] == "permissible purposes"
    assert topics["15 U.S.C. § 1681c"] == "obsolete information"
    assert topics["15 U.S.C. § 1681i"] == "disputes"


def test_a_directive_hit_mapped_to_the_same_condition_surfaces_the_fcra():
    found = authorities_for(_doc(_condition(AG_19C, DIRECTIVE_19C)), FACTS)
    assert len(found) == 1
    assert found[0]["code"] == AG_19C


def test_the_condition_without_a_credit_report_gives_nothing():
    text = "FINDINGS OF FACT\nThe applicant owes a hospital bill.\n\nPOLICIES\n"
    assert authorities_for(_doc(_condition(AG_19C)), text) == []


def test_a_credit_report_without_the_condition_gives_nothing():
    assert authorities_for(_doc(_condition("AG ¶ 19(a)")), FACTS) == []


def test_a_directive_hit_mapped_to_a_different_code_gives_nothing():
    found = authorities_for(_doc(_condition("AG ¶ 19(a)", DIRECTIVE_19C)), FACTS)
    assert found == []


def test_a_credit_report_outside_the_findings_gives_nothing():
    text = (
        "FINDINGS OF FACT\nThe applicant owes a hospital bill.\n\n"
        "ANALYSIS\nThe credit report was discussed only here.\n"
    )
    assert authorities_for(_doc(_condition(AG_19C)), text) == []


if __name__ == "__main__":
    raise SystemExit(run_module(dict(globals()), "authorities"))

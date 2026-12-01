"""Statutes that govern a cited Guideline F condition.

The table is fixed. A credit-report finding under AG ¶ 19(c) surfaces the
Fair Credit Reporting Act sections that govern how that report may be used.
The layer does not call a model and does not decide the case.
"""
from __future__ import annotations

import re

from src.segment import segment

# History of not meeting financial obligations. Directive 5220.6 numbered the
# same condition E2.A6.1.2.1; the pipeline stores that hit with this SEAD-4 code.
AG_19C = "AG ¶ 19(c)"
DIRECTIVE_19C = "E2.A6.1.2.1"

# 15 U.S.C. § 1681 is the Fair Credit Reporting Act. § 1681b lists permissible
# purposes of a consumer report, § 1681c limits obsolete information, and
# § 1681i is the dispute procedure. Checked against uscode.house.gov.
FCRA = {
    "code": AG_19C,
    "name": "Fair Credit Reporting Act",
    "citation": "15 U.S.C. § 1681",
    "sections": (
        {"citation": "15 U.S.C. § 1681b", "topic": "permissible purposes"},
        {"citation": "15 U.S.C. § 1681c", "topic": "obsolete information"},
        {"citation": "15 U.S.C. § 1681i", "topic": "disputes"},
    ),
}

_CREDIT_REPORT = re.compile(r"credit\s+reports?", re.IGNORECASE)


def triggers(condition: dict) -> bool:
    """An AG ¶ 19(c) condition, including a Directive E2.A6.1.2.1 hit mapped to it."""
    if condition.get("code") != AG_19C:
        return False
    cited = condition.get("cited_as")
    if not cited or cited == AG_19C:
        return True
    return DIRECTIVE_19C in str(cited)


def findings_of_fact(full_text: str) -> str:
    """The FINDINGS OF FACT body, or empty when that section is absent."""
    spans, _, _ = segment(full_text or "")
    span = spans.get("FINDINGS OF FACT")
    if span is None:
        return ""
    return full_text[span[0]:span[1]]


def mentions_credit_report(full_text: str) -> bool:
    """True when the findings of fact mention a credit report."""
    return _CREDIT_REPORT.search(findings_of_fact(full_text)) is not None


def authorities_for(document: dict, full_text: str) -> list[dict]:
    """FCRA sections for a credit-report AG ¶ 19(c) finding, otherwise nothing.

    Either half alone is not enough: the condition with no credit report, or a
    credit report with no AG ¶ 19(c), returns an empty list.
    """
    conditions = document.get("conditions") or []
    if not any(triggers(item) for item in conditions):
        return []
    if not mentions_credit_report(full_text):
        return []
    return [{
        "code": FCRA["code"],
        "name": FCRA["name"],
        "citation": FCRA["citation"],
        "sections": [dict(section) for section in FCRA["sections"]],
    }]

"""Sentinel-empty column checks (PROJECT_PLAN.md §11 item 5).

    python tests/test_sentinels.py
"""
from __future__ import annotations

import ast
import sys
from functools import lru_cache
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from _harness import run_module  # noqa: E402
from src import config  # noqa: E402
from src.dataset import load_cases  # noqa: E402

_NA_METHODS = frozenset({"isna", "notna", "isnull", "notnull"})
_SCAN_DIRS = ("src", "app", "notebooks")


@lru_cache(maxsize=1)
def sentinel_empty_columns() -> list[str]:
    """Return text/list columns in load_cases(pool=False) with no nulls and at least one empty value."""
    df = load_cases(pool=False)
    found: list[str] = []
    for col in df.columns:
        series = df[col]
        if series.isna().any():
            continue
        has_empty = series.map(
            lambda v: (isinstance(v, str) and v == "")
            or (not isinstance(v, (str, bytes, dict)) and hasattr(v, "__len__") and len(v) == 0)
        ).any()
        if has_empty:
            found.append(col)
    return found


def _matched_column(target: ast.AST, columns: set[str]) -> str | None:
    """Return the sentinel column name if `target` directly indexes or accesses one."""
    if isinstance(target, ast.Subscript):
        slc = target.slice
        if isinstance(slc, ast.Constant) and isinstance(slc.value, str) and slc.value in columns:
            return slc.value
        if isinstance(slc, ast.Tuple):
            for elt in slc.elts:
                if isinstance(elt, ast.Constant) and isinstance(elt.value, str) and elt.value in columns:
                    return elt.value
    elif isinstance(target, ast.Attribute) and target.attr in columns:
        return target.attr
    return None


def scan_source(source: str, columns: set[str] | list[str]) -> list[tuple[int, str]]:
    """Return (lineno, snippet) for .isna/.notna/.isnull/.notnull calls on any column in `columns`."""
    col_set = set(columns)
    tree = ast.parse(source)
    hits: list[tuple[int, str]] = []
    lines = source.splitlines()
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr in _NA_METHODS
        ):
            col = _matched_column(node.func.value, col_set)
            if col is not None:
                line = lines[node.lineno - 1].strip() if 0 < node.lineno <= len(lines) else col
                hits.append((node.lineno, line))
    return sorted(hits)


def test_sentinel_empty_columns_include_text_features_and_guidelines():
    cols = sentinel_empty_columns()
    assert "text_features" in cols, f"text_features missing from sentinel columns: {cols}"
    assert "guidelines" in cols, f"guidelines missing from sentinel columns: {cols}"


def test_no_na_checks_on_sentinel_empty_columns():
    cols = set(sentinel_empty_columns())
    problems: list[str] = []
    for folder in _SCAN_DIRS:
        root = config.REPO_ROOT / folder
        if not root.exists():
            continue
        for path in sorted(root.rglob("*.py")):
            rel = path.relative_to(config.REPO_ROOT)
            source = path.read_text(encoding="utf-8")
            for lineno, line in scan_source(source, cols):
                problems.append(f"{rel}:{lineno}: {line}")
    assert not problems, "Null checks found on sentinel-empty columns:\n" + "\n".join(problems)


def test_scanner_flags_na_calls_and_ignores_safe_patterns():
    cols = {"text_features", "guidelines"}
    flagged_sub = scan_source('df["text_features"].isna()', cols)
    assert len(flagged_sub) == 1 and flagged_sub[0][0] == 1

    flagged_attr = scan_source("df.text_features.notna()", cols)
    assert len(flagged_attr) == 1 and flagged_attr[0][0] == 1

    # Negative cases
    assert scan_source('df["text_features"].eq("")', cols) == []
    assert scan_source('df["split"].isna()', cols) == []
    assert scan_source("pd.isna(value)", cols) == []


if __name__ == "__main__":
    raise SystemExit(run_module(dict(globals()), "sentinel checks"))

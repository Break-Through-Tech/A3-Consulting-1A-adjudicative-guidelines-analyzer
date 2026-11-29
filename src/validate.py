"""Assertions over the built dataset, plus the Challenge_Data/README.md stats.

    python -m src.validate

Exits non-zero if any check fails. Each check exists because the corresponding
defect was actually observed in the source data, not as a hypothetical.
"""
from __future__ import annotations

import json
import re
import sys

import pandas as pd

from src import conditions, config, dataset, sead4_reference, segment

_DIRECTIVE_F_CODES = frozenset(
    [f"E2.A6.1.2.{i}" for i in range(1, 6)]
    + [f"E2.A6.1.3.{i}" for i in range(1, 7)]
)
_VALID_CONDITION_CODES = sead4_reference.CODES | _DIRECTIVE_F_CODES

# Phrases that must never survive into the model input. If any appear, the
# section boundaries drifted and the outcome task is silently invalidated --
# which is the single most expensive thing that can go wrong here.
_VERDICT_PHRASES = re.compile(
    r"\b(?:is|are)\s+(?:granted|denied|revoked)\b|\bclearly\s+consistent\b",
    re.IGNORECASE,
)
_AUTOGEN = re.compile(
    r"<!-- AUTOGEN:START -->.*?<!-- AUTOGEN:END -->", re.DOTALL
)


def load_clean() -> pd.DataFrame:
    """Every row and column, unnormalised -- the checks test the files as written."""
    return pd.concat([pd.read_parquet(p) for p in dataset.shard_files()], ignore_index=True)


def _codes(lists: pd.Series) -> list[str]:
    """Flatten a column of guideline-code lists."""
    return [code for codes in lists if codes is not None for code in codes]


def run_checks(df: pd.DataFrame) -> list[tuple[str, bool, str]]:
    checks: list[tuple[str, bool, str]] = []

    def check(name: str, ok: bool, detail: str = "") -> None:
        checks.append((name, bool(ok), detail))

    # Sentinels must be gone: the source encoded missingness as 'Unknown'/''
    # so df.isna() reported a clean dataset that was 8% unusable.
    sentinel_hits = 0
    for column in ("outcome", "judge"):
        if column in df:
            values = df[column].dropna().astype(str)
            sentinel_hits += values.isin(config.SENTINEL_UNKNOWN).sum()
            sentinel_hits += (values.str.strip() == "").sum()
    check("no sentinel strings in cleaned columns", sentinel_hits == 0,
          f"{sentinel_hits} found")

    bad_codes = set(_codes(df["guidelines"])) - set(config.GUIDELINE_CODES)
    check("guideline codes all within A-M", not bad_codes, str(sorted(bad_codes)))

    years = pd.to_datetime(df["date"], errors="coerce").dropna().dt.year
    out_of_range = years[(years < config.MIN_YEAR) | (years > config.MAX_YEAR)]
    check("dates within window or null", len(out_of_range) == 0,
          f"{len(out_of_range)} outside {config.MIN_YEAR}-{config.MAX_YEAR}")

    lengths = df["full_text"].str.len().fillna(0)
    bad_offsets = 0
    for name in config.EXPORTED_SECTIONS:
        column = segment.column_name(name)
        start, end = f"{column}_start", f"{column}_end"
        if start not in df:
            continue
        present = df[start].notna()
        if present.any():
            bad_offsets += int(
                ((df.loc[present, start] < 0) | (df.loc[present, end] > lengths[present])).sum()
            )
    check("section offsets index full_text", bad_offsets == 0, f"{bad_offsets} out of range")

    prefix_bad = int(
        ((df["html_prefix_len"] > 0) & ~df["full_text"].str.contains("file:///", regex=False, na=False)).sum()
    )
    check("html_prefix_len only where a header exists", prefix_bad == 0, f"{prefix_bad} mismatched")

    # Leakage is tested by SIGNAL, not by phrase presence.
    #
    # A blacklist gives false alarms: "clearly consistent" appears in 4,475
    # rows purely as a recitation of the legal standard ("DOHA was unable to
    # find that it was clearly consistent..."), and "is granted" appears in
    # procedural asides ("Department Counsel's motion to amend the SOR is
    # granted"). Neither reveals the verdict.
    #
    # What matters is whether such rows skew toward an outcome. If the phrase
    # carries no signal, its rows mirror the corpus distribution and a model
    # cannot exploit it.
    features = df["text_features"].fillna("")
    flagged = features.str.contains(_VERDICT_PHRASES, na=False)
    resolved = df["outcome"].notna()
    baseline = (df.loc[resolved, "outcome"] == "DENIED").mean()
    subset = df.loc[flagged & resolved, "outcome"]
    skew = abs((subset == "DENIED").mean() - baseline) if len(subset) else 0.0
    check(
        "verdict phrasing in text_features carries no signal",
        skew < 0.10,
        f"{int(flagged.sum())} rows contain a phrase; DENIED rate {100 * (subset == 'DENIED').mean():.1f}% "
        f"vs baseline {100 * baseline:.1f}% (skew {100 * skew:.1f}pp)",
    )

    # Structural guarantee: feature text is never drawn from the verdict region.
    #
    # Section spans themselves CAN appear out of order -- in ~0.17% of documents
    # the headers are unusual and a fact section runs past the ruling. That is a
    # property of the source, not a defect. What must hold is that such a span is
    # never used: segment.feature_spans drops it, leaving those rows with empty
    # feature text rather than leaked feature text.
    #
    # Compared against `verdict_span_*`, not `sec_decision_*` -- "Decision" is
    # frequently a caption near the top while the ruling sits under "Conclusion".
    fof_end = pd.to_numeric(df.get("sec_findings_of_fact_end"), errors="coerce")
    verdict_start = pd.to_numeric(df.get("verdict_span_start"), errors="coerce")
    out_of_order = fof_end.notna() & verdict_start.notna() & (fof_end > verdict_start)
    leaked_rows = int((out_of_order & (features.str.len() > 0)).sum())
    check(
        "out-of-order sections never reach the feature text",
        leaked_rows == 0,
        f"{leaked_rows} leaked of {int(out_of_order.sum())} out-of-order rows",
    )

    remaining = df.duplicated(["case_number", "case_type", "full_text"]).sum()
    check("no byte-identical duplicates remain", remaining == 0, f"{remaining} left")

    check("every row has a label_source", df["label_source"].notna().all(), "")

    # Frozen train/val/test split checks
    splits_path = config.OUT_DIR / "splits.parquet"
    if not splits_path.exists():
        check("Challenge_Data/splits.parquet exists", False, "file not found")
    else:
        check("Challenge_Data/splits.parquet exists", True, "")
        splits = pd.read_parquet(splits_path)

        check(
            "splits covers exactly the 21,959 pool cases",
            len(splits) == 21959,
            f"{len(splits):,} rows found",
        )

        req_cols = {"case_number", "case_type", "split_group", "split"}
        check(
            "splits has required columns",
            req_cols.issubset(set(splits.columns)),
            f"missing {req_cols - set(splits.columns)}",
        )

        valid_splits = set(splits["split"].unique()) == {"train", "val", "test"}
        check("split contains exactly train, val, test", valid_splits, str(splits["split"].unique()))

        train_grp = set(splits.loc[splits["split"] == "train", "split_group"])
        val_grp = set(splits.loc[splits["split"] == "val", "split_group"])
        test_grp = set(splits.loc[splits["split"] == "test", "split_group"])
        leakage = len(train_grp & val_grp) + len(train_grp & test_grp) + len(val_grp & test_grp)
        check("no case_number / split_group overlap across splits", leakage == 0, f"{leakage} overlapping groups")

        train_pct = (splits["split"] == "train").mean()
        val_pct = (splits["split"] == "val").mean()
        test_pct = (splits["split"] == "test").mean()
        proportions_ok = (0.68 <= train_pct <= 0.74) and (0.12 <= val_pct <= 0.17) and (0.12 <= test_pct <= 0.17)
        check(
            "split sizes match ~70/15/15 target",
            proportions_ok,
            f"train={train_pct:.1%}, val={val_pct:.1%}, test={test_pct:.1%}",
        )

        pool_mask = (
            df["use_for_training"]
            & (df["label_source"] == "formal_ruling")
            & (df["text_features"].fillna("").str.len() > 0)
        )
        pool_df = df.loc[pool_mask, ["source_url", "guideline_regime", "guidelines"]].merge(
            splits[["source_url", "split"]], on="source_url"
        )

        regime_skew = 0.0
        worst_regime = ""
        for reg in ["sead4", "directive", "unknown"]:
            p_rate = (pool_df["guideline_regime"] == reg).mean()
            for s in ["train", "val", "test"]:
                s_rate = (pool_df.loc[pool_df["split"] == s, "guideline_regime"] == reg).mean()
                diff = abs(s_rate - p_rate)
                if diff > regime_skew:
                    regime_skew = diff
                    worst_regime = reg

        check(
            "every regime appears in train, val and test at close to its pool rate",
            regime_skew < 0.02,
            f"max deviation {100 * regime_skew:.2f}pp ({worst_regime})",
        )

        guideline_skew = 0.0
        worst_code = ""
        for code in config.GUIDELINE_CODES:
            if code == "A":
                continue  # Exempt: all 4 cases in train
            has_code = pool_df["guidelines"].map(lambda g: code in g if g is not None else False)
            p_rate = has_code.mean()
            for s in ["train", "val", "test"]:
                s_rate = has_code[pool_df["split"] == s].mean()
                diff = abs(s_rate - p_rate)
                if diff > guideline_skew:
                    guideline_skew = diff
                    worst_code = code

        check(
            "every guideline appears in train, val and test at close to its pool rate (Guideline A exempt: all 4 cases in train)",
            guideline_skew < 0.02,
            f"max deviation {100 * guideline_skew:.2f}pp (Guideline {worst_code})",
        )

    # Precedent search index checks (Task 13)
    precedents_index_path = config.OUT_DIR / "precedents.faiss"
    precedents_meta_path = config.OUT_DIR / "precedents_metadata.parquet"
    if precedents_index_path.exists():
        import faiss
        idx = faiss.read_index(str(precedents_index_path))
        check("precedents.faiss covers exactly 24,238 cases at dim 384", idx.ntotal == 24238 and idx.d == 384, f"ntotal={idx.ntotal}, d={idx.d}")
    if precedents_meta_path.exists():
        pmeta = pd.read_parquet(precedents_meta_path)
        check("precedents_metadata.parquet covers exactly 24,238 cases", len(pmeta) == 24238, f"{len(pmeta):,} rows found")

    probs = condition_problems(df)
    check(
        "every extracted condition code is on the closed list",
        len(probs["bad_codes"]) == 0,
        f"{len(probs['bad_codes'])} bad hits",
    )
    check(
        "every extracted condition span indexes full_text",
        len(probs["bad_spans"]) == 0,
        f"{len(probs['bad_spans'])} bad hits",
    )
    check(
        "every kept LLM quote equals full_text[start:end]",
        len(probs["bad_quotes"]) == 0,
        f"{len(probs['bad_quotes'])} bad hits",
    )

    return checks


def condition_problems(
    df: pd.DataFrame | None = None,
    *,
    extractor=None,
    kept: pd.DataFrame | None = None,
    cases: pd.DataFrame | None = None,
) -> dict[str, list[dict]]:
    """Return bad extracted condition codes, out-of-range spans, and mismatched LLM quotes."""
    if df is None or "full_text" not in df.columns:
        df = conditions._f_cases()
    extract_fn = conditions.extract_case if extractor is None else extractor

    bad_codes: list[dict] = []
    bad_spans: list[dict] = []
    bad_quotes: list[dict] = []
    ft_by_url: dict[str, str] = {}

    for row in df.to_dict("records"):
        text = row.get("full_text") or ""
        url = row.get("source_url")
        if url is not None:
            ft_by_url[url] = text
        text_len = len(text)
        for hit in extract_fn(row):
            code = hit.get("code")
            if code not in _VALID_CONDITION_CODES:
                bad_codes.append({
                    "case_number": row.get("case_number"),
                    "source_url": url,
                    "code": code,
                })
            start = hit.get("start")
            end = hit.get("end")
            if not (isinstance(start, int) and isinstance(end, int) and 0 <= start < end <= text_len):
                bad_spans.append({
                    "case_number": row.get("case_number"),
                    "source_url": url,
                    "code": code,
                    "start": start,
                    "end": end,
                    "text_len": text_len,
                })

    if kept is None:
        kept_path = config.REPO_ROOT / "results" / "llm" / "run" / "kept.csv"
        kept = pd.read_csv(kept_path) if kept_path.exists() else pd.DataFrame()
    if cases is None:
        cases_path = config.REPO_ROOT / "results" / "llm" / "run" / "cases.csv"
        cases = pd.read_csv(cases_path) if cases_path.exists() else pd.DataFrame()

    if not kept.empty and not cases.empty:
        merged = kept.merge(cases[["custom_id", "source_url"]], on="custom_id", how="left")
        for row in merged.to_dict("records"):
            url = row.get("source_url")
            ft = ft_by_url.get(url) if pd.notna(url) else None
            start = row.get("start")
            end = row.get("end")
            quote = row.get("quote")
            # A checkout with core.autocrlf turns the line breaks inside quoted CSV
            # fields into \r\n, while full_text has \n. Compare with the \n form.
            if isinstance(quote, str):
                quote = quote.replace("\r\n", "\n")
            valid_offsets = (
                ft is not None
                and pd.notna(start)
                and pd.notna(end)
                and 0 <= int(start) < int(end) <= len(ft)
            )
            if not valid_offsets or ft[int(start):int(end)] != quote:
                bad_quotes.append({
                    "custom_id": row.get("custom_id"),
                    "source_url": url,
                    "code": row.get("code"),
                    "start": start,
                    "end": end,
                })

    return {"bad_codes": bad_codes, "bad_spans": bad_spans, "bad_quotes": bad_quotes}


def summary_stats(df: pd.DataFrame) -> dict:
    total = len(df)
    exploded = _codes(df["guidelines"])
    stored = _codes(df["guidelines_stored"])
    stats = {
        "rows": total,
        "columns": len(df.columns),
        "outcome_resolved": int(df["outcome"].notna().sum()),
        "outcome_resolved_pct": round(100 * df["outcome"].notna().mean(), 1),
        "outcome_changed": int(df["outcome_changed"].sum()),
        "date_resolved_pct": round(100 * df["date"].notna().mean(), 1),
        "judge_resolved_pct": round(100 * df["judge"].notna().mean(), 1),
        "case_type_corrected": int(df["case_type_corrected"].sum()),
        "label_source": {k: int(v) for k, v in df["label_source"].value_counts().items()},
        "guideline_regime": {k: int(v) for k, v in df["guideline_regime"].value_counts().items()},
        "case_type": {k: int(v) for k, v in df["case_type"].value_counts().items()},
        "rows_with_evidence_spans": int(
            df["guideline_subparagraphs"].map(lambda v: len(v) > 0 if v is not None else False).sum()
        ),
        "guideline_counts": {
            code: {"stored": stored.count(code), "cleaned": exploded.count(code)}
            for code in config.GUIDELINE_CODES
        },
        "text_features_present_pct": round(
            100 * (df["text_features"].fillna("").str.len() > 0).mean(), 1
        ),
    }
    splits_path = config.OUT_DIR / "splits.parquet"
    if splits_path.exists():
        splits = pd.read_parquet(splits_path)
        stats["splits"] = {k: int(v) for k, v in splits["split"].value_counts().items()}
    return stats


def render_stats_block(stats: dict, checks: list) -> str:
    lines = ["<!-- AUTOGEN:START -->",
             "<!-- Regenerated by `python -m src.validate`. Do not edit by hand. -->",
             "", "### Dataset at a glance", "",
             "| | |", "|---|---|",
             f"| Rows | {stats['rows']:,} |",
             f"| Columns | {stats['columns']} |",
             f"| Outcome resolved | {stats['outcome_resolved']:,} ({stats['outcome_resolved_pct']}%) |",
             f"| Outcome changed vs source | {stats['outcome_changed']:,} |",
             f"| Date resolved | {stats['date_resolved_pct']}% |",
             f"| Judge resolved | {stats['judge_resolved_pct']}% |",
             f"| case_type corrected | {stats['case_type_corrected']:,} |",
             f"| Rows with evidence spans | {stats['rows_with_evidence_spans']:,} |",
             f"| Leak-free feature text present | {stats['text_features_present_pct']}% |",
             "", "### Label quality tiers", "",
             "| source | rows | trust |", "|---|---:|---|"]
    trust = {
        "formal_ruling": "authoritative - the judge's written ruling",
        "inherited_from_hearing": "inherited from the reviewed hearing",
        "regex_fallback": "~60% precision - candidates only",
        "none": "no label recoverable",
    }
    for source, count in stats["label_source"].items():
        lines.append(f"| `{source}` | {count:,} | {trust.get(source, '')} |")

    lines += ["", "### Guideline counts, source vs cleaned", "",
              "| Guideline | source | cleaned | change |", "|---|---:|---:|---:|"]
    for code, values in stats["guideline_counts"].items():
        delta = values["cleaned"] - values["stored"]
        lines.append(
            f"| {code} {config.GUIDELINE_NAMES[code]} | {values['stored']:,} "
            f"| {values['cleaned']:,} | {delta:+,} |"
        )

    lines += ["", "### Citation regime", "", "| regime | rows |", "|---|---:|"]
    for regime, count in stats["guideline_regime"].items():
        lines.append(f"| `{regime}` | {count:,} |")

    if "splits" in stats:
        total_split = sum(stats["splits"].values())
        lines += ["", "### Frozen Train / Val / Test Splits", "",
                  "| split | rows | pct |", "|---|---:|---:|"]
        for split_name, count in stats["splits"].items():
            lines.append(f"| `{split_name}` | {count:,} | {100 * count / total_split:.1f}% |")

    lines += ["", "### Validation", ""]
    for name, ok, detail in checks:
        mark = "PASS" if ok else "FAIL"
        lines.append(f"- **{mark}** - {name}" + (f" ({detail})" if detail and not ok else ""))

    lines.append("<!-- AUTOGEN:END -->")
    return "\n".join(lines)


def update_readme(block: str) -> None:
    path = config.OUT_DIR / "README.md"
    if path.exists():
        original = path.read_text(encoding="utf-8")
        if _AUTOGEN.search(original):
            path.write_text(_AUTOGEN.sub(lambda _: block, original), encoding="utf-8")
            return
        path.write_text(original.rstrip() + "\n\n" + block + "\n", encoding="utf-8")
        return
    path.write_text(block + "\n", encoding="utf-8")


def main() -> int:
    df = load_clean()
    checks = run_checks(df)
    stats = summary_stats(df)

    width = max(len(name) for name, _, _ in checks)
    for name, ok, detail in checks:
        print(f"  [{'PASS' if ok else 'FAIL'}] {name.ljust(width)}  {detail}")

    update_readme(render_stats_block(stats, checks))
    (config.OUT_DIR / "validation.json").write_text(
        json.dumps({"checks": [{"name": n, "passed": o, "detail": d} for n, o, d in checks],
                    "stats": stats}, indent=2),
        encoding="utf-8",
    )

    failed = [name for name, ok, _ in checks if not ok]
    print()
    print(f"{len(checks) - len(failed)}/{len(checks)} checks passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())

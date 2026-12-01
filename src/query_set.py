"""50-Query Stratified Test Set and Precedent Retrieval Benchmark.

Builds and evaluates the 50-query test set for precedent retrieval (Task 13 milestone).
Queries are drawn exclusively from the held-out test split (Challenge_Data/splits.parquet),
stratified across all 12 test guidelines (B through M), both directions (FOR and AGAINST),
and all three decision regimes (SEAD-4, Directive 5220.6, and unknown).

Relevance Definition (established strictly beforehand):
    A candidate precedent is relevant only when:
    1. It is not the query case itself (source_url / case_number differs).
    2. It shares at least one guideline with the query (set intersection non-empty).
    3. It has the same FOR or AGAINST ruling as the query on at least one shared guideline.
       A candidate with no ruling on any shared guideline is not relevant.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src import config
from src.dataset import load_cases
from src.normalize import normalize_body

QUERY_SET_PATH = config.OUT_DIR / "retrieval_queries_50.json"

# Stratification targets: (n_against, n_for) per primary guideline
STRATIFICATION_TARGETS: dict[str, tuple[int, int]] = {
    "F": (5, 5),  # Financial Considerations: 10 queries
    "E": (4, 4),  # Personal Conduct: 8 queries
    "B": (3, 3),  # Foreign Influence: 6 queries
    "H": (3, 3),  # Drug Involvement: 6 queries
    "G": (2, 2),  # Alcohol Consumption: 4 queries
    "J": (2, 2),  # Criminal Conduct: 4 queries
    "C": (2, 1),  # Foreign Preference: 3 queries
    "D": (1, 1),  # Sexual Behavior: 2 queries
    "I": (1, 1),  # Psychological Conditions: 2 queries
    "K": (1, 1),  # Handling Protected Information: 2 queries
    "M": (1, 1),  # Use of Information Technology: 2 queries
    "L": (1, 0),  # Outside Activities: 1 query (total: 50)
}

RELEVANCE_DEFINITION = (
    "A candidate precedent is relevant only when it is not the query case itself, "
    "shares at least one guideline with the query, and has the same FOR or AGAINST ruling "
    "as the query on at least one shared guideline. A candidate with no ruling on any "
    "shared guideline is not relevant."
)


def _load_findings_by_url() -> dict[str, dict[str, str]]:
    """Load per-guideline formal findings keyed by source_url, dropping None values."""
    df = load_cases(columns=["source_url", "guideline_findings"])
    out: dict[str, dict[str, str]] = {}
    for url, findings in zip(df["source_url"], df["guideline_findings"]):
        if isinstance(findings, dict):
            cleaned = {k: v for k, v in findings.items() if v is not None}
            if cleaned:
                out[url] = cleaned
    return out


def is_precedent_relevant(query: dict[str, Any], candidate: dict[str, Any]) -> bool:
    """Evaluate whether a candidate precedent is relevant to a query under the predefined criteria."""
    # Rule 1: A case cannot cite itself as a past precedent
    if (
        (candidate.get("source_url") and candidate.get("source_url") == query.get("source_url"))
        or (candidate.get("case_number") and candidate.get("case_number") == query.get("case_number"))
    ):
        return False

    q_guidelines = set(query.get("guidelines") or [])
    c_guidelines = set(candidate.get("guidelines") or [])

    # Rule 2: Must share at least one guideline
    shared = q_guidelines & c_guidelines
    if not shared:
        return False

    # Rule 3: Same FOR or AGAINST ruling on at least one shared guideline (no outcome fallback)
    q_findings = query.get("guideline_findings") or {}
    c_findings = candidate.get("guideline_findings") or {}

    return any(
        q_findings.get(g) in ("FOR", "AGAINST")
        and c_findings.get(g) == q_findings.get(g)
        for g in shared
    )


def build_50_query_test_set(output_path: Path = QUERY_SET_PATH, seed: int = 42) -> list[dict[str, Any]]:
    """Build reproducible 50-query stratified test set from the held-out test split."""
    cols = [
        "case_number",
        "source_url",
        "split",
        "guidelines",
        "outcome",
        "guideline_findings",
        "guideline_regime",
        "text_features",
        "full_text",
        "para_offsets_fof",
    ]
    df = load_cases(pool=True, columns=cols)
    test_df = df[df["split"] == "test"].copy().reset_index(drop=True)

    rng = np.random.RandomState(seed)
    selected_rows: list[dict[str, Any]] = []
    used_case_numbers: set[str] = set()

    query_counter = 1

    for guideline, (target_against, target_for) in STRATIFICATION_TARGETS.items():
        # Match cases containing this guideline
        g_mask = test_df["guidelines"].apply(lambda gl: guideline in gl if hasattr(gl, "__iter__") else False)
        g_candidates = test_df[g_mask]

        # Select AGAINST cases
        against_pool = g_candidates[
            (g_candidates["outcome"] == "DENIED") & (~g_candidates["case_number"].isin(used_case_numbers))
        ]
        if len(against_pool) < target_against:
            raise ValueError(f"Insufficient AGAINST cases for Guideline {guideline}")
        shuffled_against = against_pool.sample(n=target_against, random_state=seed)

        for _, row in shuffled_against.iterrows():
            used_case_numbers.add(row["case_number"])
            q_text = _extract_query_text(row)
            findings_clean = {k: v for k, v in row["guideline_findings"].items() if v is not None} if isinstance(row.get("guideline_findings"), dict) else {}

            item = {
                "query_id": f"Q{query_counter:02d}",
                "case_number": row["case_number"],
                "source_url": row["source_url"],
                "split": "test",
                "primary_guideline": guideline,
                "guidelines": list(row["guidelines"]),
                "direction": "AGAINST",
                "guideline_findings": findings_clean,
                "outcome": row["outcome"],
                "guideline_regime": row["guideline_regime"],
                "query_text": q_text,
                "exact_docket_citation": f"ISCR Case No. {row['case_number']}",
                "relevance_definition": RELEVANCE_DEFINITION,
            }
            selected_rows.append(item)
            query_counter += 1

        # Select FOR cases
        if target_for > 0:
            for_pool = g_candidates[
                (g_candidates["outcome"] == "GRANTED") & (~g_candidates["case_number"].isin(used_case_numbers))
            ]
            if len(for_pool) < target_for:
                raise ValueError(f"Insufficient FOR cases for Guideline {guideline}")
            shuffled_for = for_pool.sample(n=target_for, random_state=seed)

            for _, row in shuffled_for.iterrows():
                used_case_numbers.add(row["case_number"])
                q_text = _extract_query_text(row)
                findings_clean = {k: v for k, v in row["guideline_findings"].items() if v is not None} if isinstance(row.get("guideline_findings"), dict) else {}

                item = {
                    "query_id": f"Q{query_counter:02d}",
                    "case_number": row["case_number"],
                    "source_url": row["source_url"],
                    "split": "test",
                    "primary_guideline": guideline,
                    "guidelines": list(row["guidelines"]),
                    "direction": "FOR",
                    "guideline_findings": findings_clean,
                    "outcome": row["outcome"],
                    "guideline_regime": row["guideline_regime"],
                    "query_text": q_text,
                    "exact_docket_citation": f"ISCR Case No. {row['case_number']}",
                    "relevance_definition": RELEVANCE_DEFINITION,
                }
                selected_rows.append(item)
                query_counter += 1

    assert len(selected_rows) == 50, f"Expected 50 queries, got {len(selected_rows)}"

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(selected_rows, f, indent=2)

    print(f"Generated {len(selected_rows)} stratified retrieval queries -> {output_path}")
    return selected_rows


def _extract_query_text(row: pd.Series) -> str:
    """Extract clean factual narrative representing the query fact pattern without verdict text."""
    ft = row.get("full_text") or ""
    offsets = row.get("para_offsets_fof")

    # If paragraph offsets exist, combine the first 1-2 factual paragraphs
    if offsets is not None and len(offsets) > 0:
        paras = []
        for item in offsets[:3]:
            ps, pe = int(item[0]), int(item[1])
            if pe > ps:
                clean_p = normalize_body(ft[ps:pe])
                if len(clean_p) >= 30:
                    paras.append(clean_p)
                if len(" ".join(paras)) >= 300:
                    break
        if paras:
            return " ".join(paras)

    # Fallback to initial section of text_features
    tf = row.get("text_features") or ""
    return normalize_body(tf[:600])


def load_query_set(path: Path = QUERY_SET_PATH) -> list[dict[str, Any]]:
    """Load the 50-query test set from disk."""
    if not path.exists():
        return build_50_query_test_set(output_path=path)
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def evaluate_retrieval_benchmark(
    retriever: Any,
    queries: list[dict[str, Any]] | None = None,
    modes: list[str] | None = None,
    top_k: int = 5,
) -> dict[str, dict[str, float]]:
    """Evaluate retrieval benchmark across modes on the 50-query test set.

    Computes:
        - Precision@1, Precision@3, Precision@5
        - Mean Reciprocal Rank (MRR)
        - Exact Docket / Citation Match Rate@1 and Match Rate@5
    """
    if queries is None:
        queries = load_query_set()
    if modes is None:
        modes = ["hybrid", "dense", "bm25"]

    findings_by_url = _load_findings_by_url()
    results: dict[str, dict[str, float]] = {}

    for mode in modes:
        p1_list: list[float] = []
        p3_list: list[float] = []
        p5_list: list[float] = []
        rr_list: list[float] = []
        exact_docket_hits_1: int = 0
        exact_docket_hits_5: int = 0

        for q in queries:
            # 1. Factual pattern search (fetch top_k + 2 to account for potential self-match)
            hits = retriever.search(q["query_text"], top_k=top_k + 2, mode=mode, highlight_paragraph=False)

            # Filter out self-match if present
            clean_hits = [h for h in hits if h["source_url"] != q["source_url"] and h["case_number"] != q["case_number"]][:top_k]
            for h in clean_hits:
                h["guideline_findings"] = findings_by_url.get(h["source_url"], {})

            relevant_flags = [is_precedent_relevant(q, h) for h in clean_hits]

            # Precision@K
            p1 = 1.0 if (len(relevant_flags) > 0 and relevant_flags[0]) else 0.0
            p3 = sum(relevant_flags[:3]) / min(3, max(1, len(clean_hits)))
            p5 = sum(relevant_flags[:5]) / min(5, max(1, len(clean_hits)))

            p1_list.append(p1)
            p3_list.append(p3)
            p5_list.append(p5)

            # Reciprocal Rank of first relevant precedent
            rr = 0.0
            for rank, is_rel in enumerate(relevant_flags, 1):
                if is_rel:
                    rr = 1.0 / rank
                    break
            rr_list.append(rr)

            # 2. Exact docket query search (tests exact citation retrieval)
            docket_query = q["exact_docket_citation"]
            d_hits = retriever.search(docket_query, top_k=5, mode=mode, highlight_paragraph=False)
            d_case_numbers = [h["case_number"] for h in d_hits]

            if d_case_numbers and d_case_numbers[0] == q["case_number"]:
                exact_docket_hits_1 += 1
            if q["case_number"] in d_case_numbers:
                exact_docket_hits_5 += 1

        n_q = max(1, len(queries))
        results[mode] = {
            "queries": float(n_q),
            "precision@1": round(float(np.mean(p1_list)), 4),
            "precision@3": round(float(np.mean(p3_list)), 4),
            "precision@5": round(float(np.mean(p5_list)), 4),
            "mrr": round(float(np.mean(rr_list)), 4),
            "exact_docket_hit@1": round(exact_docket_hits_1 / n_q, 4),
            "exact_docket_hit@5": round(exact_docket_hits_5 / n_q, 4),
        }

    return results


def export_team_annotation_tasks(
    retriever: Any,
    queries: list[dict[str, Any]] | None = None,
    output_json: Path = config.OUT_DIR / "retrieval_annotation_tasks.json",
    output_md: Path = config.OUT_DIR / "retrieval_annotation_tasks.md",
    output_csv: Path = config.OUT_DIR / "retrieval_relevance_sheet.csv",
) -> dict[str, Any]:
    """Export top-5 hybrid search hits for all 50 test queries partitioned across 4 teammates.

    Assignments (Task 6 in Milestone #3):
        - Aryan: Q01 - Q13 (13 queries)
        - Brian: Q14 - Q25 (12 queries)
        - Rashed: Q26 - Q37 (12 queries)
        - Sam: Q38 - Q50 (13 queries)
    """
    if queries is None:
        queries = load_query_set()

    findings_by_url = _load_findings_by_url()

    assignments = {
        "Aryan": queries[0:13],
        "Brian": queries[13:25],
        "Rashed": queries[25:37],
        "Sam": queries[37:50],
    }

    team_export: dict[str, list[dict[str, Any]]] = {}
    sheet_rows: list[dict[str, Any]] = []
    md_lines: list[str] = [
        "# Milestone #3 Task 6: Precedent Retrieval Relevance Labeling\n",
        f"**Relevance Standard:** {RELEVANCE_DEFINITION} Mark `1` if relevant, otherwise `0`.\n",
    ]

    for member, member_queries in assignments.items():
        team_export[member] = []
        md_lines.append(f"\n## Assignee: {member} ({len(member_queries)} queries)\n")

        for q in member_queries:
            hits = retriever.search(q["query_text"], top_k=7, mode="hybrid", highlight_paragraph=True)
            clean_hits = [h for h in hits if h["source_url"] != q["source_url"] and h["case_number"] != q["case_number"]][:5]

            q_guidelines = q.get("guidelines") or []
            q_findings = q.get("guideline_findings") or {}
            q_findings_str = "; ".join(f"{g} {d}" for g, d in q_findings.items() if d)
            q_case_formula = f'=HYPERLINK("{q["source_url"]}","{q["case_number"]}")'

            candidates_data = []
            md_lines.append(f"### Query `{q['query_id']}` (Case {q['case_number']})")
            md_lines.append(f"- **Primary Guideline:** `{q['primary_guideline']}` | **Direction:** `{q['direction']}` | **Regime:** `{q['guideline_regime']}`")
            md_lines.append(f"- **Fact Pattern:** \"{q['query_text'][:250]}...\"\n")
            md_lines.append("| Rank | Case Number | Guidelines | Outcome | Score (RRF) | Human Label [0/1] | Notes |")
            md_lines.append("| :--- | :--- | :--- | :--- | :--- | :--- | :--- |")

            for rank, c in enumerate(clean_hits, 1):
                c["guideline_findings"] = findings_by_url.get(c["source_url"], {})
                rule_match = 1 if is_precedent_relevant(q, c) else 0
                g_str = ",".join(c.get("guidelines") or [])
                md_lines.append(
                    f"| {rank} | [{c['case_number']}]({c['source_url']}) | {g_str} | {c['outcome']} | {c['score']:.4f} | [ ] | |"
                )
                candidates_data.append({
                    "rank": rank,
                    "case_number": c["case_number"],
                    "source_url": c["source_url"],
                    "guidelines": c.get("guidelines") or [],
                    "outcome": c["outcome"],
                    "score": c["score"],
                    "dense_score": c.get("dense_score"),
                    "bm25_score": c.get("bm25_score"),
                    "rule_relevant": rule_match,
                    "human_label": None,
                })
                sheet_rows.append({
                    "query_id": q["query_id"],
                    "reviewer": member,
                    "query_case": q_case_formula,
                    "query_guidelines": ", ".join(q_guidelines),
                    "query_findings": q_findings_str,
                    "regime": q.get("guideline_regime", ""),
                    "rank": rank,
                    "precedent_case": f'=HYPERLINK("{c["source_url"]}","{c["case_number"]}")',
                    "relevant": "",
                    "notes": "",
                    "query_url": q["source_url"],
                    "precedent_url": c["source_url"],
                })

            md_lines.append("")
            team_export[member].append({
                "query_id": q["query_id"],
                "case_number": q["case_number"],
                "source_url": q["source_url"],
                "primary_guideline": q["primary_guideline"],
                "guidelines": q_guidelines,
                "direction": q["direction"],
                "query_text": q["query_text"],
                "candidates": candidates_data,
            })

    output_json.parent.mkdir(parents=True, exist_ok=True)
    with open(output_json, "w", encoding="utf-8") as f:
        json.dump(team_export, f, indent=2)

    with open(output_md, "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines))

    sheet_cols = [
        "query_id",
        "reviewer",
        "query_case",
        "query_guidelines",
        "query_findings",
        "regime",
        "rank",
        "precedent_case",
        "relevant",
        "notes",
        "query_url",
        "precedent_url",
    ]
    pd.DataFrame(sheet_rows, columns=sheet_cols).to_csv(output_csv, index=False)

    print(f"Exported annotation tasks to {output_json}, {output_md}, and {output_csv}")
    return team_export


# Scoring the hand labels (Task 10, A3.1)

LABELS_PATH = config.OUT_DIR / "retrieval_relevance_labels.csv"
TASKS_PATH = config.OUT_DIR / "retrieval_annotation_tasks.json"
BENCHMARK_PATH = config.OUT_DIR / "retrieval_benchmark_results.json"
EVAL_MD = config.REPO_ROOT / "results" / "retrieval_eval.md"
EVAL_JSON = config.REPO_ROOT / "results" / "retrieval_eval.json"
EVAL_REGIMES = ("sead4", "directive", "unknown")
EVAL_TOP_K = 5
METRIC_DEFINITION = (
    "P@5 is the relevant hits in a query's top 5 divided by 5. MRR is 1 over the rank of the "
    "query's first relevant hit, or 0 when none is relevant. Each is averaged over queries."
)


def precision_and_rr(flags: list[int]) -> tuple[float, float]:
    """P@5 and reciprocal rank for one query, from its relevance flags in rank order."""
    top = flags[:EVAL_TOP_K]
    p5 = sum(top) / EVAL_TOP_K
    rr = next((1.0 / rank for rank, flag in enumerate(top, 1) if flag), 0.0)
    return p5, rr


def load_relevance_labels(path: Path = LABELS_PATH) -> pd.DataFrame:
    """Read the filled labels tab and check it.

    Every hit must have 1 or 0 in relevant, every query must have ranks 1 to 5 once each,
    and every query must have one regime out of sead4, directive and unknown.
    """
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    missing = {"query_id", "query_guidelines", "regime", "rank", "relevant", "query_url",
               "precedent_url"} - set(df.columns)
    if missing:
        raise ValueError(f"{path} lacks the columns {sorted(missing)}")
    df["relevant"] = df["relevant"].str.strip()
    blank = df[df["relevant"] == ""]
    if len(blank):
        where = ", ".join(f"{q} rank {r}" for q, r in zip(blank["query_id"], blank["rank"]))
        raise ValueError(f"{len(blank)} blank relevant labels: {where}")
    bad = df[~df["relevant"].isin(["0", "1"])]
    if len(bad):
        where = ", ".join(f"{q} rank {r} ({v!r})" for q, r, v in zip(bad["query_id"], bad["rank"], bad["relevant"]))
        raise ValueError(f"relevant must be 1 or 0: {where}")
    df["rank"] = df["rank"].astype(int)
    df["relevant"] = df["relevant"].astype(int)
    for qid, g in df.groupby("query_id"):
        if sorted(g["rank"]) != list(range(1, EVAL_TOP_K + 1)):
            raise ValueError(f"{qid} needs ranks 1 to {EVAL_TOP_K} once each, got {sorted(g['rank'])}")
        regimes = sorted(g["regime"].unique())
        if len(regimes) != 1 or regimes[0] not in EVAL_REGIMES:
            raise ValueError(f"{qid} has the regimes {regimes}")
    return df


def attach_rule_labels(labels: pd.DataFrame, tasks: dict[str, list[dict[str, Any]]]) -> pd.DataFrame:
    """Add rule_relevant from the annotation tasks, matched on query, rank and precedent link."""
    rule: dict[tuple[str, int], tuple[str, int]] = {}
    for member_queries in tasks.values():
        for q in member_queries:
            for c in q["candidates"]:
                rule[(q["query_id"], int(c["rank"]))] = (c["source_url"], int(c["rule_relevant"]))
    values = []
    for qid, rank, url in zip(labels["query_id"], labels["rank"], labels["precedent_url"]):
        key = (qid, int(rank))
        if key not in rule:
            raise ValueError(f"{qid} rank {rank} is not in the annotation tasks")
        if rule[key][0] != url:
            raise ValueError(f"{qid} rank {rank} links a different precedent than the annotation tasks")
        values.append(rule[key][1])
    seen = set(zip(labels["query_id"], labels["rank"].astype(int)))
    absent = sorted(k for k in rule if k not in seen)
    if absent:
        raise ValueError(f"{len(absent)} annotated hits have no label, starting with {absent[0][0]} rank {absent[0][1]}")
    out = labels.copy()
    out["rule_relevant"] = values
    return out


def score_relevance_labels(labels: pd.DataFrame) -> dict[str, Any]:
    """P@5 and MRR from the hand labels and from rule_relevant, overall and by regime.

    Also counts the hits where the hand label and the rule agree.
    """
    per_query = []
    for qid, g in labels.sort_values(["query_id", "rank"]).groupby("query_id"):
        human_p5, human_rr = precision_and_rr(g["relevant"].tolist())
        rule_p5, rule_rr = precision_and_rr(g["rule_relevant"].tolist())
        per_query.append({"query_id": qid, "regime": g["regime"].iloc[0],
                          "human_p5": human_p5, "human_mrr": human_rr,
                          "rule_p5": rule_p5, "rule_mrr": rule_rr})
    pq = pd.DataFrame(per_query)
    rows = []
    for regime in ("all",) + EVAL_REGIMES:
        sub = pq if regime == "all" else pq[pq["regime"] == regime]
        row: dict[str, Any] = {"regime": regime, "queries": int(len(sub))}
        for k in ("human_p5", "human_mrr", "rule_p5", "rule_mrr"):
            row[k] = round(float(sub[k].mean()), 4) if len(sub) else None
        rows.append(row)
    agree = int((labels["relevant"] == labels["rule_relevant"]).sum())
    return {
        "hits": int(len(labels)),
        "queries": int(len(pq)),
        "rows": rows,
        "agreement": {"agree": agree, "hits": int(len(labels)), "share": round(agree / len(labels), 4)},
    }


def missing_dataset_rulings(labels: pd.DataFrame, findings_by_url: dict[str, dict[str, str]]) -> dict[str, Any]:
    """Queries whose case has no FOR or AGAINST ruling in the dataset on any of its guidelines.

    The rule needs that ruling, so it scores every hit for these queries 0. The reviewers
    read the rulings from the decisions, so their labels can still count a hit.
    """
    queries = []
    for qid, g in labels.groupby("query_id"):
        found = findings_by_url.get(g["query_url"].iloc[0], {})
        guidelines = [x.strip() for x in g["query_guidelines"].iloc[0].split(",") if x.strip()]
        if not any(found.get(x) in ("FOR", "AGAINST") for x in guidelines):
            queries.append(qid)
    sub = labels[labels["query_id"].isin(queries)]
    return {"queries": sorted(queries), "hits": int(len(sub)),
            "human_relevant": int(sub["relevant"].sum()), "rule_relevant": int(sub["rule_relevant"].sum())}


def rule_only_modes(benchmark: dict[str, dict[str, float]]) -> list[dict[str, Any]]:
    """Dense and BM25 P@5 and MRR under the rule, from the benchmark run."""
    return [{"mode": m, "queries": int(benchmark[m]["queries"]),
             "rule_p5": benchmark[m]["precision@5"], "rule_mrr": benchmark[m]["mrr"]}
            for m in ("dense", "bm25")]


def _join_names(names: list[str]) -> str:
    return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]


def render_retrieval_eval(res: dict[str, Any], rule_only: list[dict[str, Any]]) -> str:
    """results/retrieval_eval.md."""
    def num(v: float | None) -> str:
        return "n/a" if v is None else f"{v:.3f}"

    agreement = res["agreement"]
    lines = [
        "# Retrieval precision@5 and MRR",
        "",
        "The hand labels are `Challenge_Data/retrieval_relevance_labels.csv`, the `labels` tab of the "
        f"Retrieval relevance labels sheet. They cover {res['hits']} hybrid-search hits, the top "
        f"{EVAL_TOP_K} for each of the {res['queries']} queries in `Challenge_Data/retrieval_queries_50.json`.",
        "",
        f"The relevance rule was fixed before labelling. {RELEVANCE_DEFINITION}",
        "",
        f"{METRIC_DEFINITION} The rule columns score the same hits with `rule_relevant` from "
        "`Challenge_Data/retrieval_annotation_tasks.json`.",
        "",
        "| Regime | Queries | Human P@5 | Human MRR | Rule P@5 | Rule MRR |",
        "|---|---|---|---|---|---|",
    ]
    for r in res["rows"]:
        name = "overall" if r["regime"] == "all" else r["regime"]
        lines.append(f"| {name} | {r['queries']} | {num(r['human_p5'])} | {num(r['human_mrr'])} | "
                     f"{num(r['rule_p5'])} | {num(r['rule_mrr'])} |")
    lines += ["", f"The hand label and the rule agree on {agreement['agree']} of {agreement['hits']} "
                  f"hits, {100 * agreement['share']:.1f}%."]
    gap = res.get("dataset_missing_ruling") or {}
    if gap.get("queries"):
        names = _join_names(gap["queries"])
        lines += ["", f"The dataset has no FOR or AGAINST ruling for the query case of {names}, although "
                      "each decision states its rulings. The reviewers read the rulings from the decisions and "
                      f"marked {gap['human_relevant']} of these {gap['hits']} hits relevant. The rule needs the "
                      f"dataset's ruling, so it scores all {gap['hits']} as 0."]
    lines += [
        "",
        "## Dense and BM25, rule only",
        "",
        "Only the hybrid hits were labelled by hand, so dense and BM25 are scored with the rule alone, "
        "from `Challenge_Data/retrieval_benchmark_results.json`.",
        "",
        "| Mode | Queries | Rule P@5 | Rule MRR |",
        "|---|---|---|---|",
    ]
    for m in rule_only:
        lines.append(f"| {m['mode']} | {m['queries']} | {num(m['rule_p5'])} | {num(m['rule_mrr'])} |")
    return "\n".join(lines) + "\n"


def run_score_labels(
    path: Path = LABELS_PATH,
    tasks_path: Path = TASKS_PATH,
    benchmark_path: Path = BENCHMARK_PATH,
    md_path: Path = EVAL_MD,
    json_path: Path = EVAL_JSON,
    findings_by_url: dict[str, dict[str, str]] | None = None,
) -> dict[str, Any]:
    """Score a filled labels file and write results/retrieval_eval.md and .json."""
    path = Path(path)
    labels = load_relevance_labels(path)
    with open(tasks_path, encoding="utf-8") as f:
        labels = attach_rule_labels(labels, json.load(f))
    res = score_relevance_labels(labels)
    if findings_by_url is None:
        findings_by_url = _load_findings_by_url()
    res["dataset_missing_ruling"] = missing_dataset_rulings(labels, findings_by_url)
    with open(benchmark_path, encoding="utf-8") as f:
        rule_only = rule_only_modes(json.load(f))
    try:
        labels_file = path.resolve().relative_to(config.REPO_ROOT).as_posix()
    except ValueError:
        labels_file = path.as_posix()
    payload = {
        "labels_file": labels_file,
        "relevance_definition": RELEVANCE_DEFINITION,
        "metric_definition": METRIC_DEFINITION,
        **res,
        "rule_only": rule_only,
    }
    md_path, json_path = Path(md_path), Path(json_path)
    md_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.write_text(render_retrieval_eval(res, rule_only), encoding="utf-8", newline="\n")
    json_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8", newline="\n")
    overall = res["rows"][0]
    print(f"Human P@5 {overall['human_p5']:.3f}, MRR {overall['human_mrr']:.3f}; "
          f"rule P@5 {overall['rule_p5']:.3f}, MRR {overall['rule_mrr']:.3f}; "
          f"agreement {res['agreement']['agree']} of {res['agreement']['hits']}")
    print(f"Wrote {md_path} and {json_path}")
    return payload


def main():
    import argparse
    from src.retrieval import PrecedentRetriever

    parser = argparse.ArgumentParser(description="50-Query Precedent Retrieval Benchmark (Task 3 & 10)")
    parser.add_argument("--build", action="store_true", help="Build or rebuild the 50-query test set")
    parser.add_argument("--eval", action="store_true", help="Run retrieval evaluation across dense, bm25, and hybrid")
    parser.add_argument("--export-annotations", action="store_true", help="Export labeling batches for the 4 team members")
    parser.add_argument("--score-labels", type=Path, metavar="PATH",
                        help="Score a filled relevance labels CSV and write results/retrieval_eval.md and .json")
    args = parser.parse_args()

    if args.build:
        build_50_query_test_set()
        return

    if args.score_labels:
        run_score_labels(args.score_labels)
        return

    retriever = PrecedentRetriever()

    if args.export_annotations:
        export_team_annotation_tasks(retriever)
        return

    if args.eval:
        print("Running Precedent Retrieval Benchmark across 50 Stratified Test Queries...")
        queries = load_query_set()
        results = evaluate_retrieval_benchmark(retriever, queries=queries, modes=["dense", "bm25", "hybrid"])

        print("\n" + "=" * 80)
        print("PRE-DEFINED RELEVANCE RETRIEVAL BENCHMARK RESULTS (50 QUERIES)")
        print("=" * 80)
        print(f"{'Metric':<24} | {'Dense (FAISS)':<16} | {'BM25':<16} | {'Hybrid (RRF)':<16}")
        print("-" * 80)
        for metric in ["precision@1", "precision@3", "precision@5", "mrr", "exact_docket_hit@1", "exact_docket_hit@5"]:
            d_val = results["dense"].get(metric, 0.0)
            b_val = results["bm25"].get(metric, 0.0)
            h_val = results["hybrid"].get(metric, 0.0)
            print(f"{metric:<24} | {d_val:<16.4f} | {b_val:<16.4f} | {h_val:<16.4f}")
        print("=" * 80)

        out_res = config.OUT_DIR / "retrieval_benchmark_results.json"
        with open(out_res, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)
        print(f"Saved benchmark results to {out_res}")
        return

    parser.print_help()


if __name__ == "__main__":
    main()

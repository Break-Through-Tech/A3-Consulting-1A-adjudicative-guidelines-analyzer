"""Temporal consistency audit (PROJECT_PLAN.md section 6, stretch goal 1).

    python -m src.temporal_audit

Do similar fact patterns get the same outcome and the same direction across years?
The retrieval index holds one vector per decision, built from its findings of fact.
This script clusters those vectors with k-means, then asks of each cluster whether the DENIED
rate and the AGAINST rate per guideline move with the decision year.

The 2006 move from Directive 5220.6 to the Adjudicative Guidelines and the 2017 move
to SEAD-4 changed the legal standard. A cluster that straddled one of them would show
that change as drift. So the cases are split into four strata first and clustered
inside each stratum, and no cluster crosses a boundary:

    unknown      `guideline_regime` unknown, decisions mostly from 1996 to 2007
    directive    `guideline_regime` directive
    sead4 early  `guideline_regime` sead4, decided before 8 June 2017
    sead4 late   `guideline_regime` sead4, decided on or after 8 June 2017

The year is the year of `date`. `case_year` is the docket prefix and is never used.
Direction rates use only decisions with a judge-ruled label (`formal_ruling`).

The test per cluster is the slope of a 0 or 1 outcome on the year, in percentage points
per year, with a two-sided t test. P values within one family of tests, one stratum and
one measure, are corrected with Benjamini and Hochberg. The t test treats decisions as
independent, so the q values are a screen for where to look, not a proof of drift.
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
from scipy import stats

from src import config

INDEX_PATH = config.OUT_DIR / "precedents.faiss"
METADATA_PATH = config.OUT_DIR / "precedents_metadata.parquet"
OUT_MD = config.REPO_ROOT / "results" / "temporal_audit.md"
OUT_CSV = config.REPO_ROOT / "results" / "temporal_audit.csv"

SEAD4_DATE = pd.Timestamp("2017-06-08")
STRATA = ("unknown", "directive", "sead4 early", "sead4 late")
DISPLAY = {"unknown": "Unknown regime", "directive": "Directive regime", "sead4 early": "SEAD-4 regime, before 8 June 2017",
           "sead4 late": "SEAD-4 regime, from 8 June 2017"}
CASES_PER_CLUSTER = 250
MIN_CLUSTERS, MAX_CLUSTERS = 6, 60
MIN_CLUSTER_CASES = 100
MIN_DIRECTION_CASES = 80
MIN_YEARS = 6
SEED = 42
ALPHA = 0.05
TOP = 5


def stratum_of(regime: str, date: pd.Timestamp) -> str | None:
    """The stratum a decision belongs to, or None when the regime or date is missing."""
    if pd.isna(date):
        return None
    if regime == "unknown":
        return "unknown"
    if regime == "directive":
        return "directive"
    if regime == "sead4":
        return "sead4 early" if date < SEAD4_DATE else "sead4 late"
    return None


def trend(years: np.ndarray, y: np.ndarray) -> dict:
    """OLS slope of y on the year, in percentage points per year, with its p value.

    A sample with fewer than MIN_YEARS distinct years, or an outcome that never varies,
    gets p = 1, so it can never rank as drift.
    """
    years = np.asarray(years, dtype=float)
    y = np.asarray(y, dtype=float)
    n, distinct = len(y), len(np.unique(years))
    out = {"n": int(n), "years": int(distinct), "rate": float(y.mean()) if n else float("nan"),
           "slope_pp": 0.0, "p": 1.0}
    if n < 3 or distinct < MIN_YEARS or np.ptp(y) == 0:
        return out
    x = years - years.mean()
    sxx = float((x ** 2).sum())
    slope = float((x * (y - y.mean())).sum() / sxx)
    resid = y - y.mean() - slope * x
    sigma2 = float((resid ** 2).sum() / (n - 2))
    if sigma2 == 0:
        return {**out, "slope_pp": slope * 100, "p": 0.0}
    t = slope / np.sqrt(sigma2 / sxx)
    out.update(slope_pp=slope * 100, p=float(2 * stats.t.sf(abs(t), n - 2)))
    return out


def benjamini_hochberg(p: np.ndarray) -> np.ndarray:
    """Benjamini and Hochberg adjusted p values (q values), in the order given."""
    p = np.asarray(p, dtype=float)
    if len(p) == 0:
        return p
    order = np.argsort(p)
    ranked = p[order] * len(p) / (np.arange(len(p)) + 1)
    adjusted = np.minimum.accumulate(ranked[::-1])[::-1]
    q = np.empty_like(p)
    q[order] = np.minimum(adjusted, 1.0)
    return q


def early_late(years: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """The rate among the earliest third of the cases by year and among the latest third."""
    order = np.argsort(years, kind="stable")
    third = max(len(y) // 3, 1)
    return float(np.asarray(y)[order][:third].mean()), float(np.asarray(y)[order][-third:].mean())


def cluster_vectors(vectors: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """K-means on unit vectors, which is close to spherical k-means. Returns each vector's cluster and the unit centroids.

    faiss.Kmeans.train fails on the Linux build of faiss-cpu 1.15.1 under Python 3.14 that CI uses,
    so scikit-learn does the clustering. faiss still supplies the vectors.
    """
    from sklearn.cluster import KMeans

    vectors = np.asarray(vectors, dtype=np.float32)
    unit = vectors / np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12)
    km = KMeans(n_clusters=k, n_init=1, max_iter=50, random_state=SEED).fit(unit)
    centroids = km.cluster_centers_ / np.maximum(np.linalg.norm(km.cluster_centers_, axis=1, keepdims=True), 1e-12)
    return km.labels_.astype(int), centroids.astype(np.float32)


def cluster_count(n: int) -> int:
    return int(min(max(round(n / CASES_PER_CLUSTER), MIN_CLUSTERS), MAX_CLUSTERS))


def load_cases_with_vectors() -> tuple[pd.DataFrame, np.ndarray]:
    """One row per indexed decision, in index order, with its findings of fact vector."""
    import faiss

    from src.dataset import load_cases

    index = faiss.read_index(str(INDEX_PATH))
    vectors = index.reconstruct_n(0, index.ntotal)
    meta = pd.read_parquet(METADATA_PATH, columns=["source_url"])
    cases = load_cases(pool=False, columns=["source_url", "case_number", "date", "guideline_regime", "outcome",
                                            "label_source", "guidelines", "guideline_findings"])
    frame = meta.merge(cases, on="source_url", how="left", validate="one_to_one")
    if len(frame) != len(vectors) or frame["date"].isna().all():
        raise ValueError("The index and the dataset do not line up")
    frame["year"] = frame["date"].dt.year
    frame["stratum"] = [stratum_of(r, d) for r, d in zip(frame["guideline_regime"], frame["date"])]
    return frame, vectors


def describe(frame: pd.DataFrame, rows: np.ndarray, vectors: np.ndarray, centroid: np.ndarray) -> dict:
    """The mix of guidelines in a cluster and the cases nearest its centre."""
    codes = pd.Series([c for g in frame.iloc[rows]["guidelines"] for c in g])
    top = ", ".join(f"{c} {share:.0%}" for c, share in (codes.value_counts() / len(rows)).head(3).items())
    nearest = rows[np.argsort(-(vectors[rows] @ centroid))[:3]]
    return {"guidelines": top, "examples": ", ".join(frame.iloc[nearest]["case_number"].astype(str))}


def audit(frame: pd.DataFrame, vectors: np.ndarray) -> tuple[pd.DataFrame, dict]:
    """Every cluster and measure with its trend. Also the number of clusters and cases dropped as too small."""
    rows, dropped = [], {}
    for name in STRATA:
        positions = np.flatnonzero((frame["stratum"] == name).to_numpy())
        if len(positions) < MIN_CLUSTER_CASES:
            continue
        labels, centroids = cluster_vectors(vectors[positions], cluster_count(len(positions)))
        dropped[name] = 0
        for c in range(len(centroids)):
            member = positions[labels == c]
            if len(member) < MIN_CLUSTER_CASES:
                dropped[name] += 1
                continue
            sub = frame.iloc[member]
            info = describe(frame, member, vectors, centroids[c])
            base = {"stratum": name, "cluster": c, "cases": len(member), **info}
            decided = sub[sub["outcome"].isin(["DENIED", "GRANTED"])]
            if len(decided) >= MIN_CLUSTER_CASES:
                y = decided["outcome"].eq("DENIED").to_numpy(dtype=float)
                early, late = early_late(decided["year"].to_numpy(), y)
                rows.append({**base, "measure": "DENIED rate", "early": early, "late": late,
                             **trend(decided["year"].to_numpy(), y),
                             "by_year": by_year(decided["year"].to_numpy(), y)})
            ruled = sub[sub["label_source"] == "formal_ruling"]
            for code in config.GUIDELINE_CODES:
                direction = ruled["guideline_findings"].map(lambda f, code=code: f.get(code))
                known = direction.isin(["FOR", "AGAINST"]).to_numpy()
                if known.sum() < MIN_DIRECTION_CASES:
                    continue
                y = direction[known].eq("AGAINST").to_numpy(dtype=float)
                years = ruled["year"].to_numpy()[known]
                early, late = early_late(years, y)
                rows.append({**base, "measure": f"AGAINST rate, Guideline {code}", "early": early, "late": late,
                             **trend(years, y), "by_year": by_year(years, y)})
    result = pd.DataFrame(rows)
    if result.empty:
        raise ValueError("No cluster is large enough to audit")
    result["q"] = np.nan
    for _, family in result.groupby(["stratum", "measure"]).groups.items():
        result.loc[family, "q"] = benjamini_hochberg(result.loc[family, "p"].to_numpy())
    result["change_pp"] = (result["late"] - result["early"]) * 100
    return result, dropped


def by_year(years: np.ndarray, y: np.ndarray) -> str:
    """The count and the rate in each year, such as '2009: 31 at 0.65; 2010: 28 at 0.71'."""
    frame = pd.DataFrame({"year": years.astype(int), "y": y})
    grouped = frame.groupby("year")["y"].agg(["size", "mean"])
    return "; ".join(f"{year}: {int(row['size'])} at {row['mean']:.2f}" for year, row in grouped.iterrows())


def render(result: pd.DataFrame, dropped: dict, frame: pd.DataFrame) -> str:
    lines = [
        "# Temporal consistency audit",
        "",
        "PROJECT_PLAN.md section 6, stretch goal 1. Do similar fact patterns get the same outcome and the same direction",
        "across decision years? The vectors are the retrieval index's, one per decision, built from the findings of fact.",
        "",
        "## Method",
        "",
        f"- {len(frame):,} decisions in `Challenge_Data/precedents.faiss`. The year is the year of `date`, never `case_year`.",
        "- The 2006 move to the Adjudicative Guidelines and the 2017 move to SEAD-4 changed the legal standard. So the",
        "  decisions are split into four strata first, and clustered inside each one. No cluster crosses a boundary.",
        "  SEAD-4 took effect on 8 June 2017.",
        f"- K-means on the unit vectors, one cluster per about {CASES_PER_CLUSTER} decisions, from {MIN_CLUSTERS} to {MAX_CLUSTERS} per stratum, seed {SEED}.",
        f"  A cluster with fewer than {MIN_CLUSTER_CASES} decisions is dropped.",
        "- DENIED rate uses decisions with a DENIED or GRANTED outcome. AGAINST rate uses decisions with a judge-ruled label",
        f"  and a FOR or AGAINST ruling on the guideline, and needs at least {MIN_DIRECTION_CASES} of them in the cluster.",
        f"- The test per cluster is the slope of the 0 or 1 outcome on the year, in percentage points per year, over at least {MIN_YEARS}",
        "  distinct years. P values are corrected with Benjamini and Hochberg within one stratum and one measure.",
        "  The test treats decisions as independent, so q is a screen for where to look and not proof of drift.",
        "- Early and late are the rates among the earliest and the latest third of a cluster's decisions by year.",
        "",
        "## Summary",
        "",
        "| Stratum | Years | Decisions | Clusters | Tests | Tests with q below 0.05 | Largest slope of any test (pp per year) |",
        "|---|---|---|---|---|---|---|",
    ]
    for name in STRATA:
        part = result[result["stratum"] == name]
        members = frame[frame["stratum"] == name]
        if part.empty:
            continue
        flagged = int((part["q"] < ALPHA).sum())
        biggest = part.loc[part["slope_pp"].abs().idxmax()]
        lines.append(f"| {name} | {int(members['year'].min())} to {int(members['year'].max())} | {len(members):,} | "
                     f"{part['cluster'].nunique()} | {len(part)} | {flagged} | {biggest['slope_pp']:+.2f} |")
    lines += ["", f"Clusters dropped for having fewer than {MIN_CLUSTER_CASES} decisions: "
              + ", ".join(f"{k} {v}" for k, v in dropped.items()) + ".", ""]
    for name in STRATA:
        part = result[(result["stratum"] == name)]
        if part.empty:
            continue
        lines += [f"## {DISPLAY[name]}", "",
                  "The clusters that drift most, ranked by the size of the slope among the tests with q below 0.05, or by q when none passes.", "",
                  "| Cluster | Decisions | Guidelines | Nearest cases | Measure | Tested decisions | Years | Slope (pp per year) | Early | Late | q |",
                  "|---|---|---|---|---|---|---|---|---|---|---|"]
        passing = part[part["q"] < ALPHA]
        top = (passing.reindex(passing["slope_pp"].abs().sort_values(ascending=False).index) if len(passing)
               else part.sort_values("q")).head(TOP)
        for _, r in top.iterrows():
            lines.append(f"| {int(r['cluster'])} | {int(r['cases'])} | {r['guidelines']} | {r['examples']} | {r['measure']} | "
                         f"{int(r['n'])} | {int(r['years'])} | {r['slope_pp']:+.2f} | {r['early']:.2f} | {r['late']:.2f} | {r['q']:.3f} |")
        lines += ["", "Decisions by year in the top three, as year, count and rate:", ""]
        for _, r in top.head(3).iterrows():
            lines.append(f"- Cluster {int(r['cluster'])}, {r['measure']}: {r['by_year']}")
        lines.append("")
    lines += [
        "## Reading",
        "",
        "- A slope is movement in the rate across years inside a group of decisions with similar facts, one regime or SEAD-4 era at a time.",
        "- A cluster groups decisions by the wording of their facts, not by what the judge ruled, so a drifting cluster",
        "  may still be a change in who brought cases, not in how judges ruled. The audit does not separate the two.",
        "- A change in which judges heard a kind of case would also show as drift. The audit does not adjust for the judge.",
        "- Counts per year are small in the tails of each stratum, so the early and late rates there are noisy.",
        "- The full table, every cluster and measure, is in `results/temporal_audit.csv`.",
        "",
        "Rerun with `python -m src.temporal_audit`. It needs no GPU and takes about a minute.",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    frame, vectors = load_cases_with_vectors()
    result, dropped = audit(frame, vectors)
    OUT_MD.write_text(render(result, dropped, frame), encoding="utf-8", newline="\n")
    result.drop(columns=["by_year"]).to_csv(OUT_CSV, index=False, float_format="%.6g", lineterminator="\n")
    print(f"Wrote {OUT_MD} and {OUT_CSV}")


if __name__ == "__main__":
    main()

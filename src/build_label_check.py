"""Draw the 50-case label-check sample (PROJECT_PLAN.md section 7).

    python -m src.build_label_check
    python -m src.build_label_check --score Challenge_Data/label_check_filled.csv

Produces:
    Challenge_Data/label_check.csv
    results/label_check.md and results/label_check.json, with --score

The judge-ruled labels were parsed from each decision's FORMAL FINDINGS by our
own code, and their precision has never been measured. This sample is the
hand check every model metric is reported beside.

50 pool cases are drawn at random with a fixed seed, so the same 50 come back
every time. A plain random draw is what makes the result a corpus-wide accuracy
(about +/-6 points at 95% confidence if it lands near 95%).

One row per stored guideline. For each case, the reviewer opens the decision from
its link (the DOHA site sends the PDF as a download), reads FORMAL FINDINGS
near the end, and fills in:

    guideline_correct   Y if the judge ruled on this guideline, N if not
    judge_direction     what the judge wrote: FOR, AGAINST, or none
    missed_guidelines   on the case's first row only: any guideline the judge
                        ruled on that has no row here, e.g. "E AGAINST", else blank
    notes               anything odd

Read the whole FORMAL FINDINGS section in the PDF, not a summary of it, so that
mistakes in our own section boundaries and PDF conversion are caught too.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys

import pandas as pd

from src import config
from src.build_traceability import wilson
from src.dataset import load_cases

LABEL_CHECK_PATH = config.OUT_DIR / "label_check.csv"
N_CASES = 50
SEED = 42
FILL_IN = ["guideline_correct", "judge_direction", "missed_guidelines", "notes"]
RESULTS_DIR = config.REPO_ROOT / "results"
DIRECTIONS = ("FOR", "AGAINST")
REGIMES = ("sead4", "directive", "unknown")
# Consecutive blocks of an already random sample, so each share is random too.
REVIEWERS = [("Rashed", 13), ("Sam", 13), ("Aryan", 12), ("Brian", 12)]


def reviewer_for(case: int) -> str:
    """Who checks case number `case` (1-based)."""
    end = 0
    for name, count in REVIEWERS:
        end += count
        if case <= end:
            return name
    raise ValueError(f"case {case} is beyond the {end} assigned")


def build_sample(n: int = N_CASES, seed: int = SEED) -> pd.DataFrame:
    """One row per stored guideline of `n` pool cases drawn at random."""
    pool = load_cases(columns=[
        "case_number", "source_url", "date", "guideline_regime", "guidelines", "guideline_findings",
    ])
    sample = pool.sample(n=n, random_state=seed).reset_index(drop=True)

    rows = []
    for i, case in sample.iterrows():
        for code in sorted(case["guidelines"]):
            rows.append({
                "case": i + 1,
                "reviewer": reviewer_for(i + 1),
                "case_number": case["case_number"],
                # Opens the decision from Excel or Google Sheets; source_url keeps the plain link.
                "decision": f'=HYPERLINK("{case["source_url"]}","{case["case_number"]}")',
                "date": case["date"].date().isoformat() if pd.notna(case["date"]) else "",
                "regime": case["guideline_regime"],
                "guideline": f"{code} {config.GUIDELINE_NAMES[code]}",
                "stored_direction": case["guideline_findings"].get(code) or "none",
                **{col: "" for col in FILL_IN},
                "source_url": case["source_url"],
            })
    return pd.DataFrame(rows)


def build_main() -> None:
    df = build_sample()
    df.to_csv(LABEL_CHECK_PATH, index=False)
    print(f"{df['case'].nunique()} cases, {len(df)} guideline rows -> {LABEL_CHECK_PATH}")
    print("stored directions:", df["stored_direction"].value_counts().to_dict())
    print("regimes (cases):", df.drop_duplicates("case")["regime"].value_counts().to_dict())
    cases = df.drop_duplicates("case")
    for name, _ in REVIEWERS:
        mine = cases[cases["reviewer"] == name]["case"]
        rows = (df["reviewer"] == name).sum()
        print(f"  {name}: cases {mine.min()}-{mine.max()}, {rows} rows")


# --- scoring a filled sheet ------------------------------------------------------------------

def _cell(value) -> str:
    """Strip a cell; Y, N, FOR and AGAINST go upper case, none goes lower case."""
    text = str(value).strip()
    return "none" if text.lower() == "none" else text.upper()


def normalise_sheet(filled: pd.DataFrame) -> pd.DataFrame:
    """Clean the fill-in columns and add `overridden`, `read_y`, `direction_ok` and `correct`.

    Raises ValueError for a value outside Y, N, FOR, AGAINST and none, and for a
    row with both guideline_correct and judge_direction blank.
    """
    df = filled.copy()
    for col in FILL_IN:
        df[col] = df[col].fillna("").astype(str).str.strip()
    df["guideline_correct"] = df["guideline_correct"].map(_cell)
    df["judge_direction"] = df["judge_direction"].map(_cell)
    bad = sorted(set(df["guideline_correct"]) - {"", "Y", "N"})
    if bad:
        raise ValueError(f"guideline_correct must be Y or N; found {bad}")
    bad = sorted(set(df["judge_direction"]) - {"", "FOR", "AGAINST", "none"})
    if bad:
        raise ValueError(f"judge_direction must be FOR, AGAINST or none; found {bad}")
    blank = df[(df["guideline_correct"] == "") & (df["judge_direction"] == "")]
    if len(blank):
        rows = ", ".join(f"case {r.case} {r.guideline.split()[0]}" for r in blank.itertuples())
        raise ValueError(f"{len(blank)} rows have both guideline_correct and judge_direction blank: {rows}")
    # A filled judge_direction means the judge ruled on the guideline, whatever guideline_correct says.
    df["overridden"] = (df["judge_direction"] != "") & (df["guideline_correct"] != "Y")
    df["read_y"] = (df["guideline_correct"] == "Y") | (df["judge_direction"] != "")
    df["direction_ok"] = df["read_y"] & (df["judge_direction"] == df["stored_direction"])
    df["correct"] = df["direction_ok"]
    return df


def missed_entries(text: str) -> list[str]:
    """The guidelines named in one missed_guidelines cell, e.g. 'E FOR; G AGAINST'."""
    return [p.strip() for p in re.split(r"[;\n]", text) if p.strip()]


def _rate(k: int, n: int) -> dict:
    low, high = wilson(int(k), int(n))
    return {"k": int(k), "n": int(n), "rate": k / n if n else math.nan, "low": low, "high": high}


def score_label_check(filled: pd.DataFrame) -> dict:
    """Every number of the label check, overall and by regime, as a flat dict."""
    df = normalise_sheet(filled)
    df["missed"] = df["missed_guidelines"].map(lambda t: len(missed_entries(t)))
    cases = df.groupby("case").agg(regime=("regime", "first"), rows_ok=("correct", "all"),
                                   missed=("missed", "sum")).reset_index()
    cases["case_ok"] = cases["rows_ok"] & (cases["missed"] == 0)
    out: dict = {}
    for regime in ("all", *REGIMES):
        rows = df if regime == "all" else df[df["regime"] == regime]
        cs = cases if regime == "all" else cases[cases["regime"] == regime]
        pairs = rows[rows["stored_direction"].isin(DIRECTIONS)]
        y = rows[rows["read_y"]]
        part = {
            "label_accuracy": _rate(rows["correct"].sum(), len(rows)),
            "pair_accuracy": _rate(pairs["correct"].sum(), len(pairs)),
            "guideline_precision": _rate(len(y), len(rows)),
            "direction_accuracy": _rate(y["direction_ok"].sum(), len(y)),
            "case_accuracy": _rate(cs["case_ok"].sum(), len(cs)),
            "missed_guidelines": int(cs["missed"].sum()),
            "cases_with_missed": int((cs["missed"] > 0).sum()),
        }
        for name, val in part.items():
            if isinstance(val, dict):
                for key, v in val.items():
                    out[f"{regime}_{name}_{key}"] = v
            else:
                out[f"{regime}_{name}"] = val
    out["wrong_rows"] = df[~df["correct"]][
        ["case", "case_number", "guideline", "stored_direction", "judge_direction", "notes"]].to_dict("records")
    out["overridden_rows"] = df[df["overridden"]][
        ["case", "case_number", "guideline", "stored_direction", "guideline_correct",
         "judge_direction"]].to_dict("records")
    return out


METRIC_LABELS = [
    ("label_accuracy", "Stored-label accuracy, all rows"),
    ("pair_accuracy", "Accuracy, rows stored FOR or AGAINST"),
    ("guideline_precision", "Guideline precision, rows read as Y"),
    ("direction_accuracy", "Direction accuracy, on the Y rows"),
    ("case_accuracy", "Case-level accuracy"),
]


def _fmt(res: dict, regime: str, name: str, counts: str = " of ") -> str:
    k, n = res[f"{regime}_{name}_k"], res[f"{regime}_{name}_n"]
    if n == 0:
        return f"n/a (0{counts}0)"
    return (f"{res[f'{regime}_{name}_rate']:.1%} ({k}{counts}{n}), 95% interval "
            f"{res[f'{regime}_{name}_low']:.1%} to {res[f'{regime}_{name}_high']:.1%}")


def headline(res: dict) -> str:
    return "stored-label accuracy " + _fmt(res, "all", "label_accuracy")


def render_md(res: dict) -> str:
    cols = ("all", *REGIMES)
    top = headline(res)
    L = ["# Label check", "",
         f"{res['all_case_accuracy_n']} cases drawn at random with a fixed seed, "
         f"{res['all_label_accuracy_n']} stored guideline labels, each checked by hand "
         "against FORMAL FINDINGS in the decision.", "",
         "A stored label is correct when the row reads Y and the judge direction equals the stored direction.",
         "A filled judge_direction reads the row as Y, whatever guideline_correct says.", "",
         "## Headline", "", top[0].upper() + top[1:] + ".", "",
         "## Results", "",
         "Each rate shows its counts and its Wilson 95% interval.", "",
         "| Measure | " + " | ".join(cols) + " |", "|---|" + "---|" * len(cols)]
    for name, label in METRIC_LABELS:
        L.append(f"| {label} | " + " | ".join(_fmt(res, r, name, "/") for r in cols) + " |")
    L.append("| Missed guidelines | " + " | ".join(
        f"{res[f'{r}_missed_guidelines']} in {res[f'{r}_cases_with_missed']} cases" for r in cols) + " |")
    L += ["", "A case is correct only when every one of its rows is correct and it has no missed guideline.", "",
          "## Wrong rows", ""]
    if res["wrong_rows"]:
        L += ["| Case | Case number | Guideline | Stored | Judge | Notes |", "|---|---|---|---|---|---|"]
        L += [f"| {r['case']} | {r['case_number']} | {r['guideline']} | {r['stored_direction']} | "
              f"{r['judge_direction'] or 'blank'} | {r['notes']} |" for r in res["wrong_rows"]]
    else:
        L.append("None.")
    L += ["", "## Rows where a filled direction overrode the sheet", ""]
    if res["overridden_rows"]:
        L += ["| Case | Case number | Guideline | Stored | guideline_correct | Judge |", "|---|---|---|---|---|---|"]
        L += [f"| {r['case']} | {r['case_number']} | {r['guideline']} | {r['stored_direction']} | "
              f"{r['guideline_correct'] or 'blank'} | {r['judge_direction']} |" for r in res["overridden_rows"]]
    else:
        L.append("None.")
    return "\n".join(L) + "\n"


def run_score(path: str) -> dict:
    filled = pd.read_csv(path, keep_default_na=False, encoding="utf-8-sig")
    res = score_label_check(filled)
    RESULTS_DIR.mkdir(exist_ok=True)
    (RESULTS_DIR / "label_check.md").write_text(render_md(res), encoding="utf-8")
    (RESULTS_DIR / "label_check.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(headline(res))
    for name, label in METRIC_LABELS[1:]:
        print(f"{label}: {_fmt(res, 'all', name)}")
    print(f"Missed guidelines: {res['all_missed_guidelines']}")
    print(f"wrote {RESULTS_DIR / 'label_check.md'} and {RESULTS_DIR / 'label_check.json'}")
    return res


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--score", metavar="FILLED_CSV", help="score a filled sheet and write results/label_check.*")
    args = parser.parse_args(argv)
    if args.score:
        run_score(args.score)
    else:
        build_main()


if __name__ == "__main__":
    main(sys.argv[1:])

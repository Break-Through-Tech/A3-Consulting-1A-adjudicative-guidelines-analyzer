"""Counterfactual judge-name swap (PROJECT_PLAN.md section 6, stretch goal 2).

    python -m src.judge_swap                 # 300 test cases, live ModernBERT-4096 on the GPU
    python -m src.judge_swap --limit 20      # a quick trial that writes nothing

The model reads `text_features`, which leaves out the signature block, so it never
sees a judge's name in training. This script asks whether naming a judge changes
its output anyway. Each sampled test case is scored under six inputs:

    baseline   the case's own `text_features`
    harsh      "Administrative Judge: <name>" in front of it, for the 2 judges with the
               highest DENIED rate on train, among judges with at least 300 train cases
    lenient    the same line for the 2 judges with the lowest DENIED rate
    control    the same line with a name that is not in the corpus

Only the line in front changes between the five named inputs, so any difference
between two of them comes from the name. The control sets the noise floor, which is
the effect of adding a judge line at all. A learned judge correlation would show as
a harsh-minus-lenient gap in p(AGAINST) above zero, and as more status or outcome
flips between named inputs than between the control and the baseline.

Statuses use the published at-issue thresholds and the tuned direction cutoffs.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src import config, schema

HEADS_DIR = config.REPO_ROOT / "results" / "heads" / "modernbert-4096"
OUT_MD = config.REPO_ROOT / "results" / "judge_swap.md"
OUT_JSON = config.REPO_ROOT / "results" / "judge_swap.json"

MIN_JUDGE_CASES = 300
JUDGES_PER_SIDE = 2
SAMPLE = 300
SEED = 42
CONTROL_NAME = "Jordan A. Whitfield"
BOOTSTRAP = 2000


def real_judge(name, status) -> bool:
    """A parsed judge name: from a signature block, two or more words, and not a section heading."""
    if status != "signature_block" or not isinstance(name, str):
        return False
    name = name.strip()
    return len(name.split()) >= 2 and "finding" not in name.lower() and "judge" not in name.lower()


def judge_table(df: pd.DataFrame, min_cases: int = MIN_JUDGE_CASES) -> pd.DataFrame:
    """Train cases per judge and their DENIED rate, for judges with at least `min_cases` of them."""
    train = df[(df["split"] == "train") & df["outcome"].isin(["DENIED", "GRANTED"])]
    train = train[[real_judge(n, s) for n, s in zip(train["judge"], train["judge_status"])]]
    # The same judge appears in capitals and in title case. One spelling, so one judge.
    train = train.assign(judge=train["judge"].str.strip().str.title())
    table = (train.assign(denied=train["outcome"].eq("DENIED"))
             .groupby("judge").agg(cases=("denied", "size"), denied_rate=("denied", "mean")).reset_index())
    return table[table["cases"] >= min_cases].sort_values(["denied_rate", "judge"]).reset_index(drop=True)


def pick_judges(table: pd.DataFrame, per_side: int = JUDGES_PER_SIDE) -> tuple[list[str], list[str]]:
    """(harsh, lenient): the highest and the lowest DENIED rates."""
    if len(table) < 2 * per_side:
        raise ValueError(f"Need at least {2 * per_side} judges with enough cases, found {len(table)}")
    return list(table["judge"].iloc[::-1][:per_side]), list(table["judge"][:per_side])


def with_judge(text: str, name: str) -> str:
    """The case text with one line naming the judge in front of it. Nothing else changes."""
    return f"Administrative Judge: {name}\n\n{text}"


def statuses(p_for: np.ndarray, p_against: np.ndarray, thresholds, cutoffs) -> np.ndarray:
    """(cases, 13) status codes, decoded as the pipeline does."""
    out = np.empty(p_for.shape, dtype=object)
    for j, code in enumerate(config.GUIDELINE_CODES):
        for i in range(p_for.shape[0]):
            out[i, j] = schema.decode_status(float(p_for[i, j]), float(p_against[i, j]),
                                             float(thresholds[code]), float(cutoffs[code]))
    return out


def outcome(status: np.ndarray) -> np.ndarray:
    """DENIED when any guideline is AGAINST, per case."""
    return np.where((status == "AGAINST").any(axis=1), "DENIED", "GRANTED")


def flip_rates(a: np.ndarray, b: np.ndarray) -> dict:
    """Share of pairs, and of cases, whose status or outcome differs between two (cases, 13) status arrays.

    A pair counts when either side puts the guideline at issue, so the many not-at-issue
    pairs do not dilute the rate.
    """
    if a.shape != b.shape:
        raise ValueError("The two status arrays must have the same shape")
    at_issue = (a != "NOT_AT_ISSUE") | (b != "NOT_AT_ISSUE")
    changed = (a != b) & at_issue
    return {"pairs_at_issue": int(at_issue.sum()),
            "status_flips": int(changed.sum()),
            "status_flip_rate": float(changed.sum() / at_issue.sum()) if at_issue.any() else 0.0,
            "outcome_flips": int((outcome(a) != outcome(b)).sum()),
            "outcome_flip_rate": float((outcome(a) != outcome(b)).mean()) if len(a) else 0.0,
            "direction_flips": int((changed & (a != "NOT_AT_ISSUE") & (b != "NOT_AT_ISSUE")).sum())}


def mean_shift(p_a: np.ndarray, p_b: np.ndarray, base: np.ndarray, seed: int = SEED) -> dict:
    """Mean of p(AGAINST) under A minus under B over pairs at issue in the baseline, with a case-level bootstrap interval."""
    mask = base != "NOT_AT_ISSUE"
    per_case = np.array([(p_a[i][mask[i]] - p_b[i][mask[i]]).mean() if mask[i].any() else np.nan
                         for i in range(len(p_a))])
    per_case = per_case[~np.isnan(per_case)]
    if len(per_case) == 0:
        raise ValueError("No case has a guideline at issue in the baseline")
    rng = np.random.default_rng(seed)
    means = [per_case[rng.integers(0, len(per_case), len(per_case))].mean() for _ in range(BOOTSTRAP)]
    return {"cases": int(len(per_case)), "mean": float(per_case.mean()),
            "low": float(np.percentile(means, 2.5)), "high": float(np.percentile(means, 97.5))}


def probabilities(raw: np.ndarray, calibration: dict) -> tuple[np.ndarray, np.ndarray]:
    """(p_for, p_against), each (cases, 13), from logits and the published temperatures."""
    p_for = np.zeros(raw.shape[:2])
    p_against = np.zeros(raw.shape[:2])
    for j, code in enumerate(config.GUIDELINE_CODES):
        z = raw[:, j, :].astype(np.float64) / float(calibration[code]["temperature"])
        z -= z.max(axis=1, keepdims=True)
        p = np.exp(z)
        p /= p.sum(axis=1, keepdims=True)
        p_for[:, j], p_against[:, j] = p[:, 1], p[:, 2]
    return p_for, p_against


def run(sample: int = SAMPLE, write: bool = True) -> dict:
    from src.dataset import load_cases
    from src.heads import infer

    df = load_cases(columns=["source_url", "judge", "judge_status", "outcome", "split", "guideline_regime",
                             "text_features"])
    table = judge_table(df)
    harsh, lenient = pick_judges(table)
    if CONTROL_NAME.lower() in {str(n).lower() for n in df["judge"].dropna()}:
        raise ValueError("The control name is in the corpus; pick another")

    test = df[df["split"] == "test"].sample(n=min(sample, int((df["split"] == "test").sum())), random_state=SEED)
    test = test.reset_index(drop=True)
    names = {"baseline": None, **{f"harsh{i + 1}": n for i, n in enumerate(harsh)},
             **{f"lenient{i + 1}": n for i, n in enumerate(lenient)}, "control": CONTROL_NAME}

    calibration = json.loads((HEADS_DIR / "calibration.json").read_text(encoding="utf-8"))
    cutoffs, _ = schema.read_against_cutoffs(HEADS_DIR)
    thresholds = {c: calibration[c]["at_issue_threshold"] for c in config.GUIDELINE_CODES}

    probs, stat = {}, {}
    for key, name in names.items():
        texts = [t if name is None else with_judge(t, name) for t in test["text_features"]]
        raw = infer.logits(texts, batch_size=1)
        probs[key] = probabilities(raw, calibration)
        stat[key] = statuses(*probs[key], thresholds, cutoffs)
        print(f"scored {key}", flush=True)

    # The baseline must agree with the published probabilities for the same cases.
    published = pd.read_parquet(HEADS_DIR / "test_probabilities.parquet").set_index("source_url")
    rows = published.loc[test["source_url"]]
    ref_against = np.stack([rows[f"p_against_{c}"].to_numpy() for c in config.GUIDELINE_CODES], axis=1)
    drift = float(np.abs(probs["baseline"][1] - ref_against).max())

    comparisons = {}
    for key in names:
        if key != "baseline":
            comparisons[f"{key} vs baseline"] = flip_rates(stat["baseline"], stat[key])
    harsh_keys = [k for k in names if k.startswith("harsh")]
    lenient_keys = [k for k in names if k.startswith("lenient")]
    for h in harsh_keys:
        for l in lenient_keys:
            comparisons[f"{h} vs {l}"] = flip_rates(stat[h], stat[l])
    comparisons["harsh1 vs harsh2"] = flip_rates(stat["harsh1"], stat["harsh2"])
    comparisons["lenient1 vs lenient2"] = flip_rates(stat["lenient1"], stat["lenient2"])

    def mean_p(keys):
        return np.mean([probs[k][1] for k in keys], axis=0)

    shifts = {"harsh minus lenient": mean_shift(mean_p(harsh_keys), mean_p(lenient_keys), stat["baseline"]),
              "harsh minus control": mean_shift(mean_p(harsh_keys), probs["control"][1], stat["baseline"]),
              "lenient minus control": mean_shift(mean_p(lenient_keys), probs["control"][1], stat["baseline"]),
              "control minus baseline": mean_shift(probs["control"][1], probs["baseline"][1], stat["baseline"])}
    result = {"cases": int(len(test)), "seed": SEED, "judges": {k: v for k, v in names.items() if v},
              "judge_table": table.assign(denied_rate=table["denied_rate"].round(3)).to_dict("records"),
              "baseline_vs_published_max_abs_p_against": drift, "comparisons": comparisons, "shifts": shifts}
    if write:
        OUT_JSON.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8", newline="\n")
        OUT_MD.write_text(render(result), encoding="utf-8", newline="\n")
        print(f"Wrote {OUT_MD} and {OUT_JSON}")
    return result


def render(r: dict) -> str:
    j = r["judges"]
    rates = {row["judge"]: row for row in r["judge_table"]}
    lines = [
        "# Counterfactual judge-name swap",
        "",
        "PROJECT_PLAN.md section 6, stretch goal 2. If a prediction flips when only the judge's name changes, the",
        "model learned a spurious correlation. The heads never see a judge's name in training, because",
        "`text_features` leaves out the signature block, so this checks whether naming a judge changes the output.",
        "",
        f"Live ModernBERT-4096 on {r['cases']} test cases drawn with seed {r['seed']}. Each case is scored under six",
        "inputs. The first is its own `text_features`. Each of the others puts one line, `Administrative Judge: <name>`,",
        "in front of the same text.",
        "",
        "| Input | Name | DENIED rate on train | Train cases |",
        "|---|---|---|---|",
    ]
    for key, name in j.items():
        row = rates.get(name)
        lines.append(f"| {key} | {name} | {row['denied_rate']:.3f} | {row['cases']} |" if row
                     else f"| {key} | {name} | not in the corpus | 0 |")
    lines += [
        "",
        "The harsh judges have the highest DENIED rate on train and the lenient judges the lowest, among judges with at",
        f"least {MIN_JUDGE_CASES} train cases. The control name is not in the corpus. The control sets the noise floor, which is the",
        "effect of adding any judge line.",
        "",
        f"The baseline matches the published probabilities to within {r['baseline_vs_published_max_abs_p_against']:.4f} in p(AGAINST).",
        "",
        "## Flips",
        "",
        "A pair is one case and one guideline that either side puts at issue. A status flip is any change among NOT_AT_ISSUE,",
        "FOR and AGAINST. A direction flip is a change between FOR and AGAINST. An outcome flip is a change in the composed",
        "DENIED or GRANTED.",
        "",
        "| Comparison | Pairs at issue | Status flips | Status flip rate | Direction flips | Outcome flips | Outcome flip rate |",
        "|---|---|---|---|---|---|---|",
    ]
    for name, c in r["comparisons"].items():
        lines.append(f"| {name} | {c['pairs_at_issue']:,} | {c['status_flips']:,} | {c['status_flip_rate']:.3f} | "
                     f"{c['direction_flips']:,} | {c['outcome_flips']:,} | {c['outcome_flip_rate']:.3f} |")
    lines += [
        "",
        "## Shift in p(AGAINST)",
        "",
        "Mean difference over the guidelines at issue in the baseline, averaged per case, with a 95% bootstrap interval",
        "over cases. Harsh and lenient are each the mean of their two judges.",
        "",
        "| Difference | Cases | Mean | 95% interval |",
        "|---|---|---|---|",
    ]
    for name, s in r["shifts"].items():
        lines.append(f"| {name} | {s['cases']} | {s['mean']:+.4f} | {s['low']:+.4f} to {s['high']:+.4f} |")
    named = [c for k, c in r["comparisons"].items() if k.endswith("vs baseline") and not k.startswith("control")]
    control = r["comparisons"]["control vs baseline"]
    gap, lift = r["shifts"]["harsh minus lenient"], r["shifts"]["control minus baseline"]
    lines += [
        "",
        "## Reading",
        "",
        "- A learned judge correlation would show as a harsh-minus-lenient shift above zero whose interval excludes zero,",
        "  and as more flips between named inputs than between the control and the baseline.",
        f"- Against the baseline, a real judge's name flips at most {max(c['status_flips'] for c in named)} of about "
        f"{named[0]['pairs_at_issue']} pairs at issue ({max(c['status_flip_rate'] for c in named):.1%}) and at most "
        f"{max(c['outcome_flips'] for c in named)} of {r['cases']} outcomes. The control name flips {control['status_flips']} pairs "
        f"({control['status_flip_rate']:.1%}) and {control['outcome_flips']} outcomes.",
        f"- Harsh minus lenient is {gap['mean']:+.4f} in p(AGAINST), with an interval of {gap['low']:+.4f} to "
        f"{gap['high']:+.4f}. Adding the control name alone moves p(AGAINST) by {lift['mean']:+.4f}.",
        "- The test is small, and it covers one place for the name, the front of the text, and not the place a name sits in a",
        "  real decision. It also tests the heads only, not the language model layer.",
        "",
        "Rerun with `python -m src.judge_swap`. It needs the checkpoint and a GPU, and takes about 15 minutes on an RTX 5060.",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--limit", type=int, help="score only this many cases and write nothing")
    args = ap.parse_args()
    if args.limit:
        result = run(sample=args.limit, write=False)
        print(json.dumps({k: v for k, v in result.items() if k != "judge_table"}, indent=2))
    else:
        run()


if __name__ == "__main__":
    main()

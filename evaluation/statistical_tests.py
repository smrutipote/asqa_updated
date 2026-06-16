"""
Statistical tests for paired comparisons between ASQA and a baseline.

Each comparison is reported with:
  point estimate of the difference
  95% bootstrap confidence interval (paired resampling, B=10000)
  effect size (Cohen's h for proportions, Cohen's d for continuous)
  p-value from the appropriate exact test (McNemar / Wilcoxon)

The Wilcoxon implementation now uses the BH (Benjamini–Hochberg) correction
across the metric family to control false discovery, per reviewer expectation.
"""

import json
import math
from typing import Dict, List, Sequence, Tuple

import numpy as np
from scipy.stats import wilcoxon
from statsmodels.stats.contingency_tables import mcnemar
from statsmodels.stats.multitest import multipletests

WILCOXON = "Wilcoxon signed-rank"
MCNEMAR_EXACT = "McNemar (exact)"


# ────────────────────────────────────────────────────────────────────────────
# Effect sizes
# ────────────────────────────────────────────────────────────────────────────

def cohens_h(p1: float, p2: float) -> float:
    """Effect size for the difference between two proportions."""
    p1 = min(max(p1, 1e-9), 1 - 1e-9)
    p2 = min(max(p2, 1e-9), 1 - 1e-9)
    return 2 * (math.asin(math.sqrt(p1)) - math.asin(math.sqrt(p2)))


def cohens_d_paired(a: Sequence[float], b: Sequence[float]) -> float:
    diffs = np.asarray(a) - np.asarray(b)
    sd = diffs.std(ddof=1)
    return float(diffs.mean() / sd) if sd > 0 else 0.0


# ────────────────────────────────────────────────────────────────────────────
# Bootstrap confidence intervals
# ────────────────────────────────────────────────────────────────────────────

def bootstrap_ci_diff(
    a: Sequence,
    b: Sequence,
    statistic=np.mean,
    n_boot: int = 10000,
    alpha: float = 0.05,
    rng_seed: int = 0,
) -> Tuple[float, float, float]:
    """
    Paired bootstrap CI for `statistic(a) - statistic(b)`.

    Returns (point_estimate, lo, hi).
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if len(a) != len(b):
        raise ValueError("a and b must have the same length")
    rng = np.random.default_rng(rng_seed)
    n = len(a)
    if n == 0:
        return 0.0, 0.0, 0.0
    point = float(statistic(a) - statistic(b))
    idx = rng.integers(0, n, size=(n_boot, n))
    samples = statistic(a[idx], axis=1) - statistic(b[idx], axis=1)
    lo = float(np.quantile(samples, alpha / 2))
    hi = float(np.quantile(samples, 1 - alpha / 2))
    return point, lo, hi


# ────────────────────────────────────────────────────────────────────────────
# Tests
# ────────────────────────────────────────────────────────────────────────────

def mcnemar_test(asqa: Sequence[bool], baseline: Sequence[bool], alpha: float = 0.05) -> Dict:
    asqa = list(asqa)
    baseline = list(baseline)
    a = sum(1 for x, y in zip(asqa, baseline) if x and y)
    b = sum(1 for x, y in zip(asqa, baseline) if x and not y)
    c = sum(1 for x, y in zip(asqa, baseline) if not x and y)
    d = sum(1 for x, y in zip(asqa, baseline) if not x and not y)
    table = [[a, b], [c, d]]
    try:
        res = mcnemar(table, exact=True)
        p_asqa = (a + b) / max(len(asqa), 1)
        p_base = (a + c) / max(len(asqa), 1)
        diff, lo, hi = bootstrap_ci_diff(
            [int(x) for x in asqa],
            [int(x) for x in baseline],
            statistic=lambda arr, axis=None: np.mean(arr, axis=axis),
        )
        return {
            "test": MCNEMAR_EXACT,
            "statistic": float(res.statistic),
            "pvalue": float(res.pvalue),
            "significant": bool(res.pvalue < alpha),
            "contingency_table": table,
            "asqa_rate": p_asqa,
            "baseline_rate": p_base,
            "diff": diff,
            "ci95": [lo, hi],
            "cohens_h": cohens_h(p_asqa, p_base),
        }
    except Exception as e:
        return {"test": MCNEMAR_EXACT, "error": str(e)}


def wilcoxon_test(asqa: Sequence[float], baseline: Sequence[float], alpha: float = 0.05) -> Dict:
    if len(asqa) != len(baseline):
        raise ValueError("Lists must have the same length")
    diffs = np.asarray(asqa, dtype=float) - np.asarray(baseline, dtype=float)
    if not np.any(diffs):
        return {
            "test": WILCOXON,
            "statistic": 0.0,
            "pvalue": 1.0,
            "significant": False,
            "mean_diff": 0.0,
        }
    try:
        res = wilcoxon(diffs, alternative="two-sided")
        _, lo, hi = bootstrap_ci_diff(asqa, baseline)
        return {
            "test": WILCOXON,
            "statistic": float(res.statistic),
            "pvalue": float(res.pvalue),
            "significant": bool(res.pvalue < alpha),
            "mean_diff": float(diffs.mean()),
            "median_diff": float(np.median(diffs)),
            "ci95": [lo, hi],
            "cohens_d": cohens_d_paired(asqa, baseline),
        }
    except Exception as e:
        return {"test": WILCOXON, "error": str(e)}


# ────────────────────────────────────────────────────────────────────────────
# Compose
# ────────────────────────────────────────────────────────────────────────────

def _gt_is_bug(r):
    return bool(r.get("gt_is_bug", True))


def _pred_is_bug(r):
    if isinstance(r.get("bug_report"), dict):
        return bool(r["bug_report"].get("is_real_bug", False))
    return r.get("test_passed_on_buggy") is False


def compare_systems(asqa_results: List[Dict], baseline_results: List[Dict], output_file: str) -> Dict:
    """
    Paired comparison across the full metric family with BH-corrected p-values.
    Records are paired by `bug_id` order; both lists must be aligned.
    """
    if len(asqa_results) != len(baseline_results):
        raise ValueError("Result lists must be paired and have equal length")

    asqa_detect = [_pred_is_bug(r) for r in asqa_results]
    base_detect = [_pred_is_bug(r) for r in baseline_results]

    asqa_correct = [_pred_is_bug(r) == _gt_is_bug(r) for r in asqa_results]
    base_correct = [_pred_is_bug(r) == _gt_is_bug(r) for r in baseline_results]

    asqa_costs = [r.get("cost_usd", 0) or 0 for r in asqa_results]
    base_costs = [r.get("cost_usd", 0) or 0 for r in baseline_results]

    asqa_mttr = [r.get("mttr_seconds", 0) or 0 for r in asqa_results]
    base_mttr = [r.get("mttr_seconds", 0) or 0 for r in baseline_results]

    asqa_valid = [not r.get("execution_error") for r in asqa_results]
    base_valid = [not r.get("execution_error") for r in baseline_results]

    results = {
        "prediction_agreement_mcnemar": mcnemar_test(asqa_detect, base_detect),
        "correctness_mcnemar": mcnemar_test(asqa_correct, base_correct),
        "valid_test_mcnemar": mcnemar_test(asqa_valid, base_valid),
        "cost_wilcoxon": wilcoxon_test(asqa_costs, base_costs),
        "mttr_wilcoxon": wilcoxon_test(asqa_mttr, base_mttr),
    }

    # BH correction across the metric family
    pvals = [v.get("pvalue") for v in results.values() if "pvalue" in v]
    if pvals:
        _, p_bh, _, _ = multipletests(pvals, method="fdr_bh")
        for (name, v), pbh in zip(
            [(n, v) for n, v in results.items() if "pvalue" in v], p_bh
        ):
            v["pvalue_bh"] = float(pbh)
            v["significant_bh"] = bool(pbh < 0.05)

    with open(output_file, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Statistical test results written to {output_file}")
    return results


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("asqa", help="Path to ASQA results JSONL")
    parser.add_argument("baseline", help="Path to baseline results JSONL")
    parser.add_argument("--out", default="./evaluation/results/statistical_tests.json")
    args = parser.parse_args()

    def _load(p):
        return [json.loads(l) for l in open(p) if l.strip()]

    compare_systems(_load(args.asqa), _load(args.baseline), args.out)

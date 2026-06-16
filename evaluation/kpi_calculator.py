"""
KPI Calculator - computes classification metrics, test quality, repair quality,
reliability, and efficiency metrics for ASQA pipeline results.

Metric categories (aligned with improvements.md Table A):
  Detection: precision, recall, F1, specificity, FPR, FNR, BDR, confusion matrix
  Test generation: valid test rate, bug reproduction rate, flaky rate, compile error rate
  Repair: plausible patch rate, correct patch rate
  Reliability: structured-output validity rate, completion rate
  Efficiency: tokens per agent, USD cost per bug, MTTR, retries

A "ground truth" label `gt_is_bug` (bool) is expected on each record.
If missing, records are treated as positive (legacy compatibility) and a
warning is emitted.
"""

import json
import math
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd


# ────────────────────────────────────────────────────────────────────────────
# DETECTION (classification) METRICS
# ────────────────────────────────────────────────────────────────────────────

def _pred_is_bug(r: Dict) -> bool:
    """Return the system's prediction (True = bug, False = no bug)."""
    if "bug_report" in r and isinstance(r["bug_report"], dict):
        return bool(r["bug_report"].get("is_real_bug", False))
    if "is_real_bug" in r:
        return bool(r["is_real_bug"])
    return r.get("test_passed_on_buggy") is False


def _gt_is_bug(r: Dict) -> bool:
    """Return the ground-truth label. Default True when label is missing."""
    if "gt_is_bug" in r:
        return bool(r["gt_is_bug"])
    return True


def confusion_matrix(results: List[Dict]) -> Dict[str, int]:
    """
    Build a 2x2 confusion matrix from prediction vs ground-truth labels.
    """
    tp = fp = tn = fn = 0
    for r in results:
        pred = _pred_is_bug(r)
        gt = _gt_is_bug(r)
        if pred and gt:
            tp += 1
        elif pred and not gt:
            fp += 1
        elif not pred and gt:
            fn += 1
        else:
            tn += 1
    return {"tp": tp, "fp": fp, "tn": tn, "fn": fn}


def precision(cm: Dict[str, int]) -> float:
    denom = cm["tp"] + cm["fp"]
    return cm["tp"] / denom if denom else 0.0


def recall(cm: Dict[str, int]) -> float:
    denom = cm["tp"] + cm["fn"]
    return cm["tp"] / denom if denom else 0.0


def specificity(cm: Dict[str, int]) -> float:
    denom = cm["tn"] + cm["fp"]
    return cm["tn"] / denom if denom else 0.0


def f1(cm: Dict[str, int]) -> float:
    p = precision(cm)
    r = recall(cm)
    return 2 * p * r / (p + r) if (p + r) else 0.0


def fpr(cm: Dict[str, int]) -> float:
    denom = cm["fp"] + cm["tn"]
    return cm["fp"] / denom if denom else 0.0


def fnr(cm: Dict[str, int]) -> float:
    denom = cm["fn"] + cm["tp"]
    return cm["fn"] / denom if denom else 0.0


def calculate_bdr(results: List[Dict]) -> float:
    """
    Bug Detection Rate over the bug-only subset (legacy KPI).

    Note: BDR alone can be gamed by always-positive classifiers.
    Reviewers should also see precision/F1/specificity.
    """
    bugs = [r for r in results if _gt_is_bug(r)]
    if not bugs:
        return 0.0
    detected = sum(1 for r in bugs if r.get("test_passed_on_buggy") is False or _pred_is_bug(r))
    return detected / len(bugs)


# ────────────────────────────────────────────────────────────────────────────
# TEST GENERATION QUALITY
# ────────────────────────────────────────────────────────────────────────────

def valid_test_rate(results: List[Dict]) -> float:
    """Fraction of records where the generated test compiled/imported."""
    if not results:
        return 0.0
    valid = sum(1 for r in results if not r.get("execution_error"))
    return valid / len(results)


def compile_error_rate(results: List[Dict]) -> float:
    if not results:
        return 0.0
    errs = sum(1 for r in results if r.get("execution_error"))
    return errs / len(results)


def bug_reproduction_rate(results: List[Dict]) -> float:
    """
    Fraction of bug-positive records where the generated test fails on the
    buggy revision (i.e. actually reproduces the bug).
    """
    bugs = [r for r in results if _gt_is_bug(r)]
    if not bugs:
        return 0.0
    repro = sum(
        1 for r in bugs
        if r.get("test_passed_on_buggy") is False and not r.get("execution_error")
    )
    return repro / len(bugs)


def flaky_test_rate(results: List[Dict]) -> float:
    """
    Fraction of records flagged as flaky. Requires `flaky=True` annotation,
    populated by a multi-run runner. Returns 0.0 if no records are annotated.
    """
    if not results:
        return 0.0
    flaky = sum(1 for r in results if r.get("flaky") is True)
    return flaky / len(results)


# ────────────────────────────────────────────────────────────────────────────
# REPAIR QUALITY
# ────────────────────────────────────────────────────────────────────────────

def plausible_patch_rate(results: List[Dict]) -> float:
    """
    Fraction of records where the suggested patch passes the available tests.
    Requires `patch_plausible=True` annotation set by a patch validator.
    """
    if not results:
        return 0.0
    candidates = [r for r in results if r.get("fix_patch")]
    if not candidates:
        return 0.0
    plausible = sum(1 for r in candidates if r.get("patch_plausible") is True)
    return plausible / len(candidates)


def correct_patch_rate(results: List[Dict]) -> float:
    """
    Fraction of records where the suggested patch is semantically equivalent
    to the ground-truth fix. Requires `patch_correct=True` annotation.
    """
    if not results:
        return 0.0
    candidates = [r for r in results if r.get("fix_patch")]
    if not candidates:
        return 0.0
    correct = sum(1 for r in candidates if r.get("patch_correct") is True)
    return correct / len(candidates)


# ────────────────────────────────────────────────────────────────────────────
# RELIABILITY METRICS
# ────────────────────────────────────────────────────────────────────────────

def structured_output_validity(results: List[Dict]) -> float:
    """
    Per-record share of agents that returned valid structured JSON.

    Each record may include `agent_json_valid: {agent_name: bool, ...}`.
    Falls back to a binary final-status check if absent.
    """
    if not results:
        return 0.0
    totals = 0
    valid = 0
    for r in results:
        per_agent = r.get("agent_json_valid")
        if isinstance(per_agent, dict) and per_agent:
            totals += len(per_agent)
            valid += sum(1 for v in per_agent.values() if v)
        else:
            totals += 1
            valid += 1 if r.get("final_status") not in (None, "failed", "pending") else 0
    return valid / totals if totals else 0.0


def completion_rate(results: List[Dict]) -> float:
    if not results:
        return 0.0
    done = sum(1 for r in results if r.get("final_status") not in (None, "failed", "pending"))
    return done / len(results)


# ────────────────────────────────────────────────────────────────────────────
# EFFICIENCY METRICS
# ────────────────────────────────────────────────────────────────────────────

def calculate_avg_cost(results: List[Dict]) -> float:
    costs = [r.get("cost_usd") or r.get("total_cost_usd") or 0.0 for r in results]
    costs = [c for c in costs if c]
    return sum(costs) / len(results) if costs and results else 0.0


def calculate_mttr(results: List[Dict]) -> float:
    times = []
    for r in results:
        if r.get("mttr_seconds"):
            times.append(r["mttr_seconds"])
        elif r.get("pipeline_start_time") and r.get("pipeline_end_time"):
            times.append(r["pipeline_end_time"] - r["pipeline_start_time"])
    return sum(times) / len(times) if times else 0.0


def avg_retries(results: List[Dict]) -> float:
    if not results:
        return 0.0
    retries = [r.get("retry_count", 0) for r in results]
    return sum(retries) / len(retries)


def per_agent_token_breakdown(results: List[Dict]) -> Dict[str, Dict[str, float]]:
    """
    Aggregate per-agent token usage.

    Each record may include `agent_tokens: {agent: {input, output, cost_usd}}`.
    Returns averages per agent across all records that report it.
    """
    agg: Dict[str, Dict[str, float]] = {}
    counts: Dict[str, int] = {}
    for r in results:
        per_agent = r.get("agent_tokens")
        if not isinstance(per_agent, dict):
            continue
        for agent, stats in per_agent.items():
            if not isinstance(stats, dict):
                continue
            slot = agg.setdefault(agent, {"input": 0.0, "output": 0.0, "cost_usd": 0.0})
            counts[agent] = counts.get(agent, 0) + 1
            for k in ("input", "output", "cost_usd"):
                slot[k] += float(stats.get(k, 0) or 0)
    for agent, slot in agg.items():
        n = counts.get(agent, 1)
        for k in slot:
            slot[k] = slot[k] / n
    return agg


# ────────────────────────────────────────────────────────────────────────────
# DRIVER
# ────────────────────────────────────────────────────────────────────────────

def load_pipeline_results(results_path: str) -> List[Dict]:
    results: List[Dict] = []
    if os.path.exists(results_path):
        with open(results_path) as f:
            for line in f:
                if line.strip():
                    results.append(json.loads(line))
    return results


def generate_kpi_summary(results_path: str, output_csv: str) -> Dict:
    results = load_pipeline_results(results_path)
    cm = confusion_matrix(results)

    kpis = {
        # Detection
        "Precision": precision(cm),
        "Recall": recall(cm),
        "F1": f1(cm),
        "Specificity": specificity(cm),
        "False Positive Rate": fpr(cm),
        "False Negative Rate": fnr(cm),
        "BDR (legacy)": calculate_bdr(results),
        # Test generation
        "Valid Test Rate": valid_test_rate(results),
        "Compile/Import Error Rate": compile_error_rate(results),
        "Bug Reproduction Rate": bug_reproduction_rate(results),
        "Flaky Test Rate": flaky_test_rate(results),
        # Repair
        "Plausible Patch Rate": plausible_patch_rate(results),
        "Correct Patch Rate": correct_patch_rate(results),
        # Reliability
        "Structured Output Validity": structured_output_validity(results),
        "Completion Rate": completion_rate(results),
        # Efficiency
        "Avg Cost per Bug (USD)": calculate_avg_cost(results),
        "Mean Time to Report (sec)": calculate_mttr(results),
        "Avg Retries": avg_retries(results),
        # Counts
        "Total Records": len(results),
        "Confusion TP": cm["tp"],
        "Confusion FP": cm["fp"],
        "Confusion TN": cm["tn"],
        "Confusion FN": cm["fn"],
    }

    df = pd.DataFrame([kpis])
    df.to_csv(output_csv, index=False)
    print(f"KPI summary written to {output_csv}")

    agent_tokens = per_agent_token_breakdown(results)
    if agent_tokens:
        agent_csv = output_csv.replace(".csv", "_per_agent_tokens.csv")
        pd.DataFrame(agent_tokens).T.to_csv(agent_csv)
        print(f"Per-agent token breakdown written to {agent_csv}")

    return kpis


if __name__ == "__main__":
    results_path = os.getenv("RESULTS_PATH", "./evaluation/results") + "/pipeline_outputs.jsonl"
    output_csv = os.getenv("RESULTS_PATH", "./evaluation/results") + "/kpi_summary.csv"

    kpis = generate_kpi_summary(results_path, output_csv)

    print("\nKPI Summary:")
    for key, value in kpis.items():
        if isinstance(value, float):
            print(f"  {key}: {value:.4f}")
        else:
            print(f"  {key}: {value}")

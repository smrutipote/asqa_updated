"""
Compute the full metric suite from a directory of <system>.jsonl outputs.

Reports per system:
  Detection: TP/FP/TN/FN, precision, recall, F1, specificity, FPR, FNR
  Reliability: completion rate, structured-output rate, retries
  Efficiency: MTTR mean/median/p90/std, cost mean/sum, tokens per agent
  Test quality (static-only): valid-test rate (Python ast.parse)
  Patch quality: text-match correctness vs ground-truth diff

Outputs a Markdown summary that can be pasted into trial_report.md.

Usage:
    python scripts/compute_metrics.py --dir evaluation/results/trial_mixed
"""

import argparse
import ast
import json
import math
import os
import re
import statistics
from collections import Counter
from pathlib import Path


def load(path):
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]


def _pred_is_bug(r):
    br = r.get("bug_report")
    if isinstance(br, dict):
        for k in ("is_real_bug", "bug_found", "is_bug"):
            if k in br:
                return bool(br[k])
        v = br.get("verdict")
        if isinstance(v, str):
            return v.lower() in ("bug_found", "bug", "real_bug", "yes", "true")
    fs = (r.get("final_status") or "").lower()
    if fs in ("bug_found", "completed_bug"):
        return True
    if fs in ("no_bug", "benign"):
        return False
    if fs == "failed":
        return None  # cannot count
    # Last resort: test_passed_on_buggy False means test caught a bug
    tp = r.get("test_passed_on_buggy")
    if tp is False:
        return True
    if tp is True:
        return False
    return None


def _gt_is_bug(r):
    if "gt_is_bug" in r:
        return bool(r["gt_is_bug"])
    bid = r.get("bug_id", "")
    if bid.startswith("benign"):
        return False
    return True


def confusion(records):
    tp = fp = tn = fn = unk = 0
    for r in records:
        pred = _pred_is_bug(r)
        gt = _gt_is_bug(r)
        if pred is None:
            unk += 1
            continue
        if pred and gt:
            tp += 1
        elif pred and not gt:
            fp += 1
        elif not pred and gt:
            fn += 1
        else:
            tn += 1
    return {"tp": tp, "fp": fp, "tn": tn, "fn": fn, "unknown": unk}


def safe_div(a, b):
    return a / b if b else 0.0


def metrics_from_cm(cm):
    p = safe_div(cm["tp"], cm["tp"] + cm["fp"])
    r = safe_div(cm["tp"], cm["tp"] + cm["fn"])
    f1 = safe_div(2 * p * r, p + r) if (p + r) else 0.0
    spec = safe_div(cm["tn"], cm["tn"] + cm["fp"])
    fpr = 1 - spec if (cm["tn"] + cm["fp"]) else 0.0
    fnr = 1 - r if (cm["tp"] + cm["fn"]) else 0.0
    return {"precision": p, "recall": r, "f1": f1, "specificity": spec, "fpr": fpr, "fnr": fnr}


def python_test_valid(src):
    if not src:
        return False
    try:
        ast.parse(src)
        return True
    except SyntaxError:
        return False


def normalize_patch(diff):
    if not diff:
        return ""
    lines = []
    for line in diff.splitlines():
        if line.startswith(("--- ", "+++ ", "diff ", "index ")):
            continue
        if line.startswith("@@"):
            continue
        line = line.rstrip()
        if line:
            lines.append(line)
    return "\n".join(lines)


def patch_text_match(suggested, ground_truth):
    if not suggested or not ground_truth:
        return False
    return normalize_patch(suggested) == normalize_patch(ground_truth)


def patch_similarity(suggested, ground_truth):
    import difflib
    a, b = normalize_patch(suggested), normalize_patch(ground_truth)
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    return difflib.SequenceMatcher(None, a, b).ratio()


def bootstrap_ci(values, fn, n_iter=2000, alpha=0.05, seed=42):
    import random
    rng = random.Random(seed)
    if not values:
        return (0.0, 0.0)
    stats = []
    n = len(values)
    for _ in range(n_iter):
        sample = [values[rng.randrange(n)] for _ in range(n)]
        stats.append(fn(sample))
    stats.sort()
    lo = stats[int(n_iter * alpha / 2)]
    hi = stats[int(n_iter * (1 - alpha / 2))]
    return (lo, hi)


def summarize_system(records, bug_diff_map=None):
    cm = confusion(records)
    m = metrics_from_cm(cm)

    completion = sum(1 for r in records if (r.get("final_status") or "").lower() != "failed") / max(len(records), 1)
    mttrs = [r["mttr_seconds"] for r in records if r.get("mttr_seconds") is not None]
    costs = [r["cost_usd"] for r in records if r.get("cost_usd") is not None]
    retries = [r.get("retry_count") or 0 for r in records]

    valid_test = sum(1 for r in records if python_test_valid(r.get("generated_test") or "")) / max(len(records), 1)

    # Patch text-match (against r['fix_diff'] or bug_diff_map by bug_id).
    # Only evaluate on TRUE bug records — a "correct fix" for a benign record
    # is meaningless (there is no bug to fix).
    correct_patches = 0
    patch_sims = []
    n_patches_eval = 0
    for r in records:
        if not _gt_is_bug(r):
            continue
        gt = r.get("ground_truth_patch") or r.get("fix_diff")
        if not gt and bug_diff_map:
            bid = r.get("bug_id", "")
            gt = bug_diff_map.get(bid) or bug_diff_map.get(bid.replace("benign_inv_", ""))
        if gt and r.get("fix_patch"):
            n_patches_eval += 1
            if patch_text_match(r["fix_patch"], gt):
                correct_patches += 1
            patch_sims.append(patch_similarity(r["fix_patch"], gt))
    correct_patch_rate = safe_div(correct_patches, n_patches_eval) if n_patches_eval else float("nan")
    mean_sim = statistics.mean(patch_sims) if patch_sims else float("nan")

    # JSON-validity per agent (if recorded)
    json_valid_rates = {}
    if records and records[0].get("agent_json_valid"):
        agents = list(records[0]["agent_json_valid"].keys())
        for a in agents:
            ok = sum(1 for r in records if (r.get("agent_json_valid") or {}).get(a))
            json_valid_rates[a] = ok / len(records)

    return {
        "n": len(records),
        "cm": cm,
        "metrics": m,
        "completion": completion,
        "mttr_mean": statistics.mean(mttrs) if mttrs else 0.0,
        "mttr_median": statistics.median(mttrs) if mttrs else 0.0,
        "mttr_p90": (sorted(mttrs)[int(0.9 * len(mttrs))] if mttrs else 0.0),
        "mttr_std": statistics.pstdev(mttrs) if len(mttrs) > 1 else 0.0,
        "cost_mean": statistics.mean(costs) if costs else 0.0,
        "cost_total": sum(costs) if costs else 0.0,
        "retries_mean": statistics.mean(retries) if retries else 0.0,
        "valid_test_rate": valid_test,
        "correct_patch_rate": correct_patch_rate,
        "patch_mean_similarity": mean_sim,
        "n_patches_eval": n_patches_eval,
        "json_valid_rates": json_valid_rates,
    }


def build_bug_diff_map():
    """Map bug_id -> ground-truth diff from data/processed/*.jsonl."""
    m = {}
    proc = Path("data/processed")
    for f in proc.glob("*_bugs.jsonl"):
        for line in f.read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            m[r["bug_id"]] = r.get("diff", "")
    return m


def fmt_pct(x):
    if math.isnan(x):
        return "—"
    return f"{x*100:.1f}%"


def fmt_num(x, decimals=2):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "—"
    return f"{x:.{decimals}f}"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dir", required=True, help="Directory containing <system>.jsonl files")
    p.add_argument("--out", default=None, help="Optional Markdown output path")
    args = p.parse_args()

    bug_diff_map = build_bug_diff_map()
    rows = []
    for f in sorted(Path(args.dir).glob("*.jsonl")):
        system = f.stem
        recs = load(f)
        if not recs:
            print(f"[skip] {system} has 0 records")
            continue
        s = summarize_system(recs, bug_diff_map=bug_diff_map)
        rows.append((system, s))

    if not rows:
        print("No data.")
        return

    # Print Markdown
    lines = []
    lines.append(f"## Measured metrics ({args.dir})\n")
    lines.append("### Detection (combined bug + benign records)\n")
    lines.append("| System | n | TP | FP | TN | FN | Precision | Recall | F1 | Specificity | FPR | Completion |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for sys, s in rows:
        cm, m = s["cm"], s["metrics"]
        lines.append(
            f"| **{sys}** | {s['n']} | {cm['tp']} | {cm['fp']} | {cm['tn']} | {cm['fn']} "
            f"| {fmt_pct(m['precision'])} | {fmt_pct(m['recall'])} | {fmt_pct(m['f1'])} "
            f"| {fmt_pct(m['specificity'])} | {fmt_pct(m['fpr'])} | {fmt_pct(s['completion'])} |"
        )

    lines.append("\n### Efficiency, cost, reliability\n")
    lines.append("| System | MTTR mean (s) | MTTR median | MTTR p90 | Cost mean ($) | Cost total ($) | Mean retries | Valid-test rate |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for sys, s in rows:
        lines.append(
            f"| **{sys}** | {fmt_num(s['mttr_mean'], 1)} | {fmt_num(s['mttr_median'], 1)} | {fmt_num(s['mttr_p90'], 1)} "
            f"| {fmt_num(s['cost_mean'], 4)} | {fmt_num(s['cost_total'], 2)} "
            f"| {fmt_num(s['retries_mean'], 2)} | {fmt_pct(s['valid_test_rate'])} |"
        )

    lines.append("\n### Repair quality (text-match against ground-truth diff)\n")
    lines.append("| System | Patches with ground truth | Exact-text correct | Mean diff similarity |")
    lines.append("|---|---|---|---|")
    for sys, s in rows:
        lines.append(
            f"| **{sys}** | {s['n_patches_eval']} | {fmt_pct(s['correct_patch_rate'])} | {fmt_num(s['patch_mean_similarity'], 3)} |"
        )

    lines.append("\n### Structured-output JSON validity (per agent, ASQA only)\n")
    for sys, s in rows:
        if s["json_valid_rates"]:
            lines.append(f"- **{sys}**: " + ", ".join(f"{a}={fmt_pct(v)}" for a, v in s["json_valid_rates"].items()))

    output = "\n".join(lines)
    print(output)
    if args.out:
        Path(args.out).write_text(output)
        print(f"\nWritten to {args.out}")


if __name__ == "__main__":
    main()

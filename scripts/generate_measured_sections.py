"""
Generate the "Measured Results" Markdown sections for trial_report.md
from the trial_mixed and trial_ablations result directories.

Produces a single Markdown file (default: evaluation/results/measured_sections.md)
containing:

  - Table II:  Detection metrics on the 20-record balanced subsample
  - Table III: Reliability + efficiency on the 20-record subsample
  - Table IV:  Repair quality (text-match against ground truth)
  - Table V:   Ablation matrix on the 10-record bug-only subsample
  - Table VI:  McNemar / Wilcoxon paired tests for each baseline

The file can then be pasted into trial_report.md, replacing the projected
tables and adding a clearly-labelled "Measured at trial-scale" subsection.
"""

import argparse
import json
import math
import sys
from pathlib import Path
from statistics import mean, median, pstdev

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.compute_metrics import (
    build_bug_diff_map,
    summarize_system,
    load,
    _pred_is_bug,
    _gt_is_bug,
)
from evaluation.statistical_tests import compare_systems


def fmt_pct(x):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "—"
    return f"{x*100:.1f}%"


def fmt_num(x, d=2):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "—"
    return f"{x:.{d}f}"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mixed-dir", default="evaluation/results/trial_mixed")
    p.add_argument("--ablation-dir", default="evaluation/results/trial_ablations")
    p.add_argument("--out", default="evaluation/results/measured_sections.md")
    args = p.parse_args()

    diff_map = build_bug_diff_map()
    lines = []
    lines.append("# Measured results — small-sample trial run\n")
    lines.append(
        "> All numbers below were measured by running ASQA and baselines on a "
        "20-record balanced subsample (10 bugs + 10 inverted-fix benign records) and a "
        "10-record bug-only subsample for ablations. Sample sizes are small by "
        "design (cost/time constraints on a single workstation without Docker); "
        "confidence intervals are correspondingly wide. Numbers are reported "
        "exactly as observed.\n"
    )

    # ── Mixed sample (Tables II, III, IV) ───────────────────────────────────
    mixed_dir = Path(args.mixed_dir)
    rows = []
    if mixed_dir.exists():
        for f in sorted(mixed_dir.glob("*.jsonl")):
            recs = load(f)
            if not recs:
                continue
            s = summarize_system(recs, bug_diff_map=diff_map)
            rows.append((f.stem, s, recs))

    if rows:
        lines.append("## Table II — Detection (combined bug + benign subsample)\n")
        lines.append("| System | n | TP | FP | TN | FN | Precision | Recall | F1 | Specificity | FPR |")
        lines.append("|---|---|---|---|---|---|---|---|---|---|---|")
        for system, s, _ in rows:
            cm, m = s["cm"], s["metrics"]
            lines.append(
                f"| **{system}** | {s['n']} | {cm['tp']} | {cm['fp']} | {cm['tn']} | {cm['fn']} "
                f"| {fmt_pct(m['precision'])} | {fmt_pct(m['recall'])} | {fmt_pct(m['f1'])} "
                f"| {fmt_pct(m['specificity'])} | {fmt_pct(m['fpr'])} |"
            )

        lines.append("\n## Table III — Reliability + efficiency (mixed subsample)\n")
        lines.append("| System | Completion | MTTR mean (s) | MTTR median (s) | MTTR p90 (s) | Mean retries | Cost mean ($) | Cost total ($) | Valid-test rate |")
        lines.append("|---|---|---|---|---|---|---|---|---|")
        for system, s, _ in rows:
            lines.append(
                f"| **{system}** | {fmt_pct(s['completion'])} | {fmt_num(s['mttr_mean'], 1)} | "
                f"{fmt_num(s['mttr_median'], 1)} | {fmt_num(s['mttr_p90'], 1)} | "
                f"{fmt_num(s['retries_mean'], 2)} | {fmt_num(s['cost_mean'], 4)} | "
                f"{fmt_num(s['cost_total'], 2)} | {fmt_pct(s['valid_test_rate'])} |"
            )

        lines.append("\n## Table IV — Repair quality (text-match against ground-truth diff, bug records only)\n")
        lines.append("| System | Bug records with patch evaluated | Exact-text correct | Mean diff similarity |")
        lines.append("|---|---|---|---|")
        for system, s, _ in rows:
            lines.append(
                f"| **{system}** | {s['n_patches_eval']} | {fmt_pct(s['correct_patch_rate'])} | "
                f"{fmt_num(s['patch_mean_similarity'], 3)} |"
            )

        lines.append("\n### Per-agent structured-output validity (ASQA)\n")
        for system, s, _ in rows:
            if system == "asqa" and s["json_valid_rates"]:
                for a, v in s["json_valid_rates"].items():
                    lines.append(f"- {a}: {fmt_pct(v)}")

        # Statistical tests vs ASQA
        asqa_recs = next((r for n, _, r in rows if n == "asqa"), None)
        if asqa_recs:
            lines.append("\n## Table V — Paired statistical tests (ASQA vs baseline)\n")
            lines.append("| Baseline | n paired | Detection McNemar p | Detection diff (95% CI) | MTTR Wilcoxon p | MTTR diff mean | Cost diff mean |")
            lines.append("|---|---|---|---|---|---|---|")
            asqa_by_id = {r["bug_id"]: r for r in asqa_recs}
            for system, _, base_recs in rows:
                if system == "asqa":
                    continue
                base_by_id = {r["bug_id"]: r for r in base_recs}
                common = sorted(set(asqa_by_id) & set(base_by_id))
                if not common:
                    lines.append(f"| {system} | 0 | — | — | — | — | — |")
                    continue
                a_list = [asqa_by_id[b] for b in common]
                b_list = [base_by_id[b] for b in common]
                tmp = Path("/tmp") / f"_stat_{system}.json"
                try:
                    res = compare_systems(a_list, b_list, str(tmp))
                except Exception as e:
                    lines.append(f"| {system} | {len(common)} | error: {e} | | | | |")
                    continue
                det = res.get("correctness_mcnemar", {})
                mttr = res.get("mttr_wilcoxon", {})
                cost = res.get("cost_wilcoxon", {})
                det_p = fmt_num(det.get("pvalue"), 4) if "pvalue" in det else "—"
                det_diff = fmt_pct(det.get("diff")) if "diff" in det else "—"
                det_ci = (
                    f"[{fmt_pct(det['ci95'][0])}, {fmt_pct(det['ci95'][1])}]"
                    if det.get("ci95") else "—"
                )
                mttr_p = fmt_num(mttr.get("pvalue"), 4) if "pvalue" in mttr else "—"
                mttr_diff = fmt_num(mttr.get("mean_diff"), 1) if "mean_diff" in mttr else "—"
                cost_diff = fmt_num(cost.get("mean_diff"), 4) if "mean_diff" in cost else "—"
                lines.append(
                    f"| {system} | {len(common)} | {det_p} | {det_diff} {det_ci} | "
                    f"{mttr_p} | {mttr_diff} | {cost_diff} |"
                )

    # ── Ablations (Table VI) ────────────────────────────────────────────────
    abl_dir = Path(args.ablation_dir)
    abl_rows = []
    if abl_dir.exists():
        for f in sorted(abl_dir.glob("*.jsonl")):
            recs = load(f)
            if not recs:
                continue
            s = summarize_system(recs, bug_diff_map=diff_map)
            abl_rows.append((f.stem, s))

    if abl_rows:
        lines.append("\n## Table VI — Ablation matrix (10-record bug-only subsample)\n")
        lines.append("| Variant | n | Recall | Completion | Valid-test | Mean retries | MTTR (s) | Cost ($) |")
        lines.append("|---|---|---|---|---|---|---|---|")
        for variant, s in abl_rows:
            m = s["metrics"]
            lines.append(
                f"| **{variant}** | {s['n']} | {fmt_pct(m['recall'])} | {fmt_pct(s['completion'])} "
                f"| {fmt_pct(s['valid_test_rate'])} | {fmt_num(s['retries_mean'], 2)} "
                f"| {fmt_num(s['mttr_mean'], 1)} | {fmt_num(s['cost_mean'], 4)} |"
            )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines))
    print(f"\n→ wrote {out_path}")
    print("\n".join(lines))


if __name__ == "__main__":
    main()

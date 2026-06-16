"""
Pairwise statistical comparison between ASQA and each baseline, using
evaluation/statistical_tests.compare_systems.

Usage:
    python scripts/run_statistical_tests.py --dir evaluation/results/trial_mixed
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from evaluation.statistical_tests import compare_systems


def load_aligned(asqa_path: Path, baseline_path: Path):
    asqa = [json.loads(l) for l in open(asqa_path) if l.strip()]
    base = [json.loads(l) for l in open(baseline_path) if l.strip()]
    asqa_map = {r["bug_id"]: r for r in asqa}
    base_map = {r["bug_id"]: r for r in base}
    common = [bid for bid in asqa_map if bid in base_map]
    common.sort()
    return [asqa_map[b] for b in common], [base_map[b] for b in common], common


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dir", required=True)
    args = p.parse_args()

    d = Path(args.dir)
    asqa_path = d / "asqa.jsonl"
    if not asqa_path.exists():
        raise SystemExit(f"No asqa.jsonl in {d}")

    summary = []
    for baseline_file in sorted(d.glob("*.jsonl")):
        if baseline_file.name == "asqa.jsonl":
            continue
        name = baseline_file.stem
        asqa_recs, base_recs, common = load_aligned(asqa_path, baseline_file)
        if not common:
            print(f"[skip] {name}: no paired records with ASQA")
            continue
        out = d / f"_stats_{name}.json"
        res = compare_systems(asqa_recs, base_recs, str(out))
        print(f"\n=== ASQA vs {name} (n={len(common)} paired) ===")
        for k, v in res.items():
            if "error" in v:
                print(f"  {k}: ERROR {v['error']}")
                continue
            extras = []
            if "pvalue" in v:
                extras.append(f"p={v['pvalue']:.4g}")
            if "pvalue_bh" in v:
                extras.append(f"p_BH={v['pvalue_bh']:.4g}")
            if "ci95" in v:
                extras.append(f"95%CI=[{v['ci95'][0]:.3f}, {v['ci95'][1]:.3f}]")
            if "cohens_d" in v:
                extras.append(f"d={v['cohens_d']:.2f}")
            if "cohens_h" in v:
                extras.append(f"h={v['cohens_h']:.2f}")
            print(f"  {k}: {' '.join(extras)}")
        summary.append({"baseline": name, "n_paired": len(common), "results": res})

    out_summary = d / "_stats_summary.json"
    out_summary.write_text(json.dumps(summary, indent=2))
    print(f"\nWritten summary to {out_summary}")


if __name__ == "__main__":
    main()

"""
Run every ASQA ablation variant on a custom input JSONL.

Usage:
    python scripts/run_ablations_subsample.py \
        --input data/processed/subsample_bugs_10.jsonl \
        --tag trial_ablations \
        --variants full,no_retry,no_runner,no_bug_reporter,homogeneous_gpt,homogeneous_claude,no_structured_schema
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dotenv import load_dotenv
load_dotenv(override=True)

from pipeline.ablations import ABLATIONS, build_ablation
from run_pipeline import run_pipeline_on_bug, save_result


def load_records(path: str) -> list:
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input", required=True)
    p.add_argument("--tag", required=True)
    p.add_argument("--variants", default=",".join(ABLATIONS.keys()))
    p.add_argument("--out-dir", default="evaluation/results")
    args = p.parse_args()

    variants = [v.strip() for v in args.variants.split(",") if v.strip()]
    bad = set(variants) - set(ABLATIONS.keys())
    if bad:
        raise SystemExit(f"Unknown variants: {bad}")

    records = load_records(args.input)
    print(f"Loaded {len(records)} records from {args.input}")
    out_dir = Path(args.out_dir) / args.tag
    out_dir.mkdir(parents=True, exist_ok=True)

    for variant in variants:
        print(f"\n=== Ablation: {variant} ===")
        # Reset env flags that previous variants may have set
        os.environ.pop("ASQA_FORCE_BACKEND", None)
        os.environ.pop("ASQA_NO_STRUCTURED", None)
        graph = build_ablation(variant)
        out_path = out_dir / f"{variant}.jsonl"
        open(out_path, "w").close()
        for i, r in enumerate(records, 1):
            t0 = time.time()
            try:
                result = run_pipeline_on_bug(graph, r)
                save_result(result, str(out_path))
                print(
                    f"  [{i}/{len(records)}] {r['bug_id']} "
                    f"-> {result.get('final_status')} "
                    f"({time.time()-t0:.1f}s, ${result.get('total_cost_usd', 0):.4f})",
                    flush=True,
                )
            except Exception as e:
                print(f"  [{i}/{len(records)}] {r['bug_id']} ERROR: {e}", flush=True)


if __name__ == "__main__":
    main()

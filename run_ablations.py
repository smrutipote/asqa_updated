"""
Run every ASQA ablation variant over the same bug records.

Usage:
    python run_ablations.py [max_bugs] [--only variant1,variant2,...]

Outputs go to evaluation/results/ablation_<variant>.jsonl, one record per bug
per variant.
"""

import argparse
import json
import os
import time
from pathlib import Path
from typing import Dict, Generator

from dotenv import load_dotenv
load_dotenv(override=True)

from pipeline.ablations import ABLATIONS, build_ablation
from run_pipeline import load_bug_records, run_pipeline_on_bug, save_result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("max_bugs", nargs="?", type=int, default=None)
    parser.add_argument("--only", default="", help="comma-separated variant names")
    parser.add_argument("--results-dir", default=None)
    args = parser.parse_args()

    variants = list(ABLATIONS.keys())
    if args.only:
        keep = [v.strip() for v in args.only.split(",") if v.strip()]
        unknown = set(keep) - set(variants)
        if unknown:
            raise SystemExit(f"Unknown variants: {unknown}")
        variants = keep

    results_dir = args.results_dir or os.getenv("RESULTS_PATH", "./evaluation/results")
    os.makedirs(results_dir, exist_ok=True)

    for variant in variants:
        print(f"\n=== Ablation: {variant} ===")
        graph = build_ablation(variant)
        out_path = os.path.join(results_dir, f"ablation_{variant}.jsonl")
        # Truncate
        open(out_path, "w").close()

        count = 0
        for record in load_bug_records():
            if args.max_bugs and count >= args.max_bugs:
                break
            print(f"  [{count + 1}] {record['bug_id']}")
            try:
                result = run_pipeline_on_bug(graph, record)
                save_result(result, out_path)
            except Exception as e:
                print(f"    ERROR: {e}")
            count += 1

        print(f"  → {count} records written to {out_path}")


if __name__ == "__main__":
    main()

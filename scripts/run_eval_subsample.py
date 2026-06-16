"""
Run ASQA + 4 baselines on an arbitrary JSONL of records. Writes one
JSONL output per system into evaluation/results/<tag>/.

Usage:
    python scripts/run_eval_subsample.py \
        --input data/processed/subsample_mixed_20.jsonl \
        --tag trial_mixed \
        --systems asqa,gpt4o,claude,multistep,diff_heuristic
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

from pipeline.graph import build_graph
from run_pipeline import run_pipeline_on_bug, save_result
from run_baselines import run_baseline_on_bug, save_baseline_result
from baselines.single_agent_gpt4o import run_single_agent_gpt4o
from baselines.single_agent_claude import run_single_agent_claude
from baselines.multistep_prompting import run_multistep_prompting
from baselines.diff_heuristic import run_diff_heuristic


BASELINES = {
    "gpt4o":          run_single_agent_gpt4o,
    "claude":         run_single_agent_claude,
    "multistep":      run_multistep_prompting,
    "diff_heuristic": run_diff_heuristic,
}


def load_records(path: str) -> list:
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]


def run_asqa_on(records, out_path):
    g = build_graph()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    open(out_path, "w").close()
    for i, r in enumerate(records, 1):
        t0 = time.time()
        try:
            result = run_pipeline_on_bug(g, r)
            save_result(result, out_path)
            print(f"  [{i}/{len(records)}] {r['bug_id']} -> {result.get('final_status')} ({time.time()-t0:.1f}s, ${result.get('total_cost_usd', 0):.4f})", flush=True)
        except Exception as e:
            print(f"  [{i}/{len(records)}] {r['bug_id']} ERROR: {e}", flush=True)


def run_baseline_on(records, baseline_name, out_path):
    fn = BASELINES[baseline_name]
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    open(out_path, "w").close()
    for i, r in enumerate(records, 1):
        t0 = time.time()
        try:
            result = run_baseline_on_bug(fn, r)
            save_baseline_result(result, out_path)
            print(f"  [{i}/{len(records)}] {r['bug_id']} -> {result.get('final_status')} ({time.time()-t0:.1f}s)", flush=True)
        except Exception as e:
            print(f"  [{i}/{len(records)}] {r['bug_id']} ERROR: {e}", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input", required=True)
    p.add_argument("--tag", required=True)
    p.add_argument("--systems", default="asqa,gpt4o,claude,multistep,diff_heuristic")
    p.add_argument("--out-dir", default="evaluation/results")
    args = p.parse_args()

    records = load_records(args.input)
    print(f"Loaded {len(records)} records from {args.input}")
    out_dir = Path(args.out_dir) / args.tag
    out_dir.mkdir(parents=True, exist_ok=True)

    systems = [s.strip() for s in args.systems.split(",") if s.strip()]
    for s in systems:
        print(f"\n=== System: {s} ===")
        out_path = out_dir / f"{s}.jsonl"
        if s == "asqa":
            run_asqa_on(records, str(out_path))
        elif s in BASELINES:
            run_baseline_on(records, s, str(out_path))
        else:
            print(f"  (unknown system, skipped)")


if __name__ == "__main__":
    main()

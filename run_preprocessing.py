#!/usr/bin/env python3
"""
Data Ingestion Pipeline Orchestrator

Loads bugs from all three benchmarks (BugsInPy, Defects4J, SWE-bench Verified)
and writes standardised bug records to JSONL files in data/processed/.

This is a one-time preprocessing step. Run this before run_pipeline.py.

Environment Variables:
    BUGSINPY_REPO_PATH: Path to cloned BugsInPy repository (default: ./data/raw/bugsinpy)
    PROCESSED_DATA_PATH: Path to write processed data (default: ./data/processed)
"""

import os
import sys
import json
import argparse
from pathlib import Path
from typing import Optional

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))

from data.loaders.bugsinpy_loader import load_bugsinpy_bugs
from data.loaders.defects4j_loader import load_defects4j_bugs
from data.loaders.swebench_loader import load_swebench_bugs
from data.loaders.benign_loader import (
    add_bug_labels,
    build_dataset as build_benign_dataset,
)


def ensure_output_dir(output_path: str) -> None:
    """Create output directory if it doesn't exist."""
    os.makedirs(output_path, exist_ok=True)


def process_bugsinpy(output_path: str, bugsinpy_repo_path: Optional[str] = None) -> int:
    """
    Load BugsInPy bugs and write to JSONL.
    
    Args:
        output_path: Directory to write output files
        bugsinpy_repo_path: Path to BugsInPy repository (default from env or ./data/raw/bugsinpy)
        
    Returns:
        Count of bugs loaded
    """
    if bugsinpy_repo_path is None:
        bugsinpy_repo_path = os.getenv("BUGSINPY_REPO_PATH", "./data/raw/bugsinpy")
    
    if not Path(bugsinpy_repo_path).exists():
        print(f"⚠️  BugsInPy repo not found at {bugsinpy_repo_path}")
        print(f"   Clone with: git clone https://github.com/soarsmu/BugsInPy {bugsinpy_repo_path}")
        return 0
    
    output_file = os.path.join(output_path, "bugsinpy_bugs.jsonl")
    
    print(f"\n📦 Loading BugsInPy bugs from {bugsinpy_repo_path}...")
    
    bug_count = 0
    with open(output_file, "w") as f:
        for bug_record in load_bugsinpy_bugs(bugsinpy_repo_path):
            f.write(json.dumps(bug_record) + "\n")
            bug_count += 1
    
    print(f"✓ Wrote {bug_count} BugsInPy bugs to {output_file}")
    return bug_count


def process_defects4j(output_path: str) -> int:
    """
    Load Defects4J bugs and write to JSONL.
    
    Args:
        output_path: Directory to write output files
        
    Returns:
        Count of bugs loaded
    """
    print(f"\n📦 Loading Defects4J bugs...")
    
    try:
        output_file = os.path.join(output_path, "defects4j_bugs.jsonl")
        bug_count = 0
        
        with open(output_file, "w") as f:
            for bug_record in load_defects4j_bugs():
                f.write(json.dumps(bug_record) + "\n")
                bug_count += 1
        
        print(f"✓ Wrote {bug_count} Defects4J bugs to {output_file}")
        return bug_count
    except Exception as e:
        print(f"⚠️  Defects4J loader failed: {e}")
        print(f"   Make sure Defects4J is installed and initialized")
        return 0


def process_swebench(output_path: str) -> int:
    """
    Load SWE-bench Verified bugs and write to JSONL.
    
    Args:
        output_path: Directory to write output files
        
    Returns:
        Count of bugs loaded
    """
    print(f"\n📦 Loading SWE-bench Verified bugs from HuggingFace...")
    
    try:
        output_file = os.path.join(output_path, "swebench_bugs.jsonl")
        bug_count = 0
        
        with open(output_file, "w") as f:
            for bug_record in load_swebench_bugs():
                f.write(json.dumps(bug_record) + "\n")
                bug_count += 1
        
        print(f"✓ Wrote {bug_count} SWE-bench bugs to {output_file}")
        return bug_count
    except Exception as e:
        print(f"⚠️  SWE-bench loader failed: {e}")
        print(f"   Install with: pip install datasets")
        return 0


def process_benign(output_path: str, repo_specs: list, per_category_cap: int = 50) -> int:
    """
    Mine benign (non-bug) commits from the supplied repos and write to JSONL.

    Args:
        output_path: Directory to write output files
        repo_specs: Iterable of "path:name:language" strings
        per_category_cap: Per-category record cap

    Returns:
        Number of benign records written (0 if no repos supplied)
    """
    if not repo_specs:
        print("\n⚠️  No --benign-repo specs supplied; skipping benign mining.")
        print("   Example: --benign-repo data/raw/bugsinpy/projects/keras:keras:python")
        return 0

    triples = []
    for spec in repo_specs:
        parts = spec.split(":")
        if len(parts) != 3:
            print(f"⚠️  --benign-repo expects path:name:language, got {spec!r}; skipping.")
            continue
        triples.append(tuple(parts))

    output_file = os.path.join(output_path, "benign_records.jsonl")
    print(f"\n📦 Mining benign records from {len(triples)} repo(s)...")
    build_benign_dataset(triples, output_file, per_category_cap=per_category_cap)
    # Count what we just wrote
    try:
        with open(output_file) as f:
            return sum(1 for line in f if line.strip())
    except OSError:
        return 0


def stamp_bug_labels(output_path: str) -> None:
    """Ensure every existing *_bugs.jsonl has gt_is_bug=True on each record."""
    for fname in ("bugsinpy_bugs.jsonl", "defects4j_bugs.jsonl", "swebench_bugs.jsonl"):
        path = os.path.join(output_path, fname)
        if os.path.exists(path):
            add_bug_labels(path)


def main():
    """Main preprocessing orchestration."""
    parser = argparse.ArgumentParser(
        description="Run data ingestion pipeline for ASQA",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python run_preprocessing.py                    # Load all datasets
  python run_preprocessing.py --bugsinpy-only   # Load only BugsInPy
  python run_preprocessing.py --no-swebench      # Skip SWE-bench Verified
        """,
    )
    parser.add_argument(
        "--bugsinpy-only",
        action="store_true",
        help="Load only BugsInPy dataset",
    )
    parser.add_argument(
        "--defects4j-only",
        action="store_true",
        help="Load only Defects4J dataset",
    )
    parser.add_argument(
        "--swebench-only",
        action="store_true",
        help="Load only SWE-bench Verified dataset",
    )
    parser.add_argument(
        "--no-bugsinpy",
        action="store_true",
        help="Skip BugsInPy dataset",
    )
    parser.add_argument(
        "--no-defects4j",
        action="store_true",
        help="Skip Defects4J dataset",
    )
    parser.add_argument(
        "--no-swebench",
        action="store_true",
        help="Skip SWE-bench Verified dataset",
    )
    parser.add_argument(
        "--benign-repo",
        action="append",
        default=[],
        help="path:name:language triple for benign mining (repeatable)",
    )
    parser.add_argument(
        "--benign-per-category-cap",
        type=int,
        default=50,
        help="Per-category record cap for benign mining (default: 50)",
    )
    parser.add_argument(
        "--no-stamp-labels",
        action="store_true",
        help="Skip stamping gt_is_bug=True on existing *_bugs.jsonl files",
    )
    parser.add_argument(
        "--output-path",
        type=str,
        default=os.getenv("PROCESSED_DATA_PATH", "./data/processed"),
        help="Directory to write processed data (default: ./data/processed)",
    )
    parser.add_argument(
        "--bugsinpy-path",
        type=str,
        default=os.getenv("BUGSINPY_REPO_PATH", "./data/raw/bugsinpy"),
        help="Path to BugsInPy repository (default: ./data/raw/bugsinpy)",
    )
    
    args = parser.parse_args()
    
    # Determine which datasets to load
    load_bugsinpy = not args.no_bugsinpy
    load_defects4j = not args.no_defects4j
    load_swebench = not args.no_swebench
    
    if args.bugsinpy_only:
        load_defects4j = load_swebench = False
    elif args.defects4j_only:
        load_bugsinpy = load_swebench = False
    elif args.swebench_only:
        load_bugsinpy = load_defects4j = False
    
    # Ensure output directory exists
    ensure_output_dir(args.output_path)
    
    print("=" * 60)
    print("ASQA Data Ingestion Pipeline")
    print("=" * 60)
    print(f"Output path: {args.output_path}")
    
    total_bugs = 0
    
    if load_bugsinpy:
        total_bugs += process_bugsinpy(args.output_path, args.bugsinpy_path)

    if load_defects4j:
        total_bugs += process_defects4j(args.output_path)

    if load_swebench:
        total_bugs += process_swebench(args.output_path)

    # Stamp gt_is_bug=True on every bug record so downstream evaluation
    # has a ground-truth label even if older JSONL files were generated
    # before the loaders were taught to emit it.
    if not args.no_stamp_labels:
        print("\n📦 Stamping gt_is_bug=True on bug records...")
        stamp_bug_labels(args.output_path)

    benign_count = process_benign(
        args.output_path,
        args.benign_repo,
        per_category_cap=args.benign_per_category_cap,
    )
    total_bugs += benign_count

    print("\n" + "=" * 60)
    print(f"✓ Pipeline complete: {total_bugs} records loaded total ({benign_count} benign)")
    print("=" * 60)

    return 0


if __name__ == "__main__":
    sys.exit(main())

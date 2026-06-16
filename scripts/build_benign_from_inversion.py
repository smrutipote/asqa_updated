"""
Build benign / non-bug control records by inverting bug records.

For every input bug record `r`, emit a benign twin `r'` such that:
  - r'.diff is the *reverse* of r.diff (the fix applied, not the bug introduced)
  - r'.buggy_commit = r.fixed_commit (treat the fixed state as input)
  - r'.fixed_commit = r.fixed_commit (no further change needed)
  - r'.gt_is_bug = False
  - r'.benign_category = "inverted_fix"

This produces semantically valid negative controls: the diff represents a
correct change that already fixes a known bug, so a calibrated detector
should label it `no_bug`.

Usage:
    python scripts/build_benign_from_inversion.py \
        --in data/processed/bugsinpy_bugs.jsonl \
        --out data/processed/benign_records.jsonl \
        --n 100
"""

import argparse
import json
import random
import re
from pathlib import Path


def invert_diff(diff: str) -> str:
    """Swap '-' and '+' prefixes on hunk body lines; leave headers/hunks alone."""
    out_lines = []
    for line in diff.splitlines():
        if line.startswith(("---", "+++", "@@", "diff ", "index ")):
            out_lines.append(line)
        elif line.startswith("-"):
            out_lines.append("+" + line[1:])
        elif line.startswith("+"):
            out_lines.append("-" + line[1:])
        else:
            out_lines.append(line)
    return "\n".join(out_lines)


def invert_record(rec: dict) -> dict:
    inv = dict(rec)
    inv["bug_id"] = f"benign_inv_{rec.get('bug_id', 'unknown')}"
    inv["source"] = f"benign:inverted:{rec.get('source','')}"
    inv["diff"] = invert_diff(rec.get("diff", ""))
    inv["buggy_commit"] = rec.get("fixed_commit", "")
    inv["fixed_commit"] = rec.get("fixed_commit", "")
    inv["gt_is_bug"] = False
    inv["benign_category"] = "inverted_fix"
    inv["split"] = "test"
    return inv


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--in", dest="inp", required=True, help="Input bug JSONL")
    p.add_argument("--out", required=True, help="Output benign JSONL")
    p.add_argument("--n", type=int, default=100, help="Number of benign records")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    rng = random.Random(args.seed)
    with open(args.inp) as f:
        bugs = [json.loads(l) for l in f if l.strip()]
    rng.shuffle(bugs)

    selected = bugs[: args.n]
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w") as f:
        for b in selected:
            inv = invert_record(b)
            # Skip if diff is empty after inversion
            if not inv["diff"].strip():
                continue
            f.write(json.dumps(inv) + "\n")
    print(f"Wrote {len(selected)} benign records to {out_path}")


if __name__ == "__main__":
    main()

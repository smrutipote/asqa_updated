"""
Build stratified subsamples for the trial-report experiments.

Outputs:
  data/processed/subsample_mixed_20.jsonl   – 10 bugs + 10 benign (balanced)
  data/processed/subsample_bugs_10.jsonl    – 10 bug-only records for ablations
"""

import json
import random
from pathlib import Path


def load_jsonl(path: str) -> list:
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]


def main() -> None:
    rng = random.Random(42)
    bugs = load_jsonl("data/processed/bugsinpy_bugs.jsonl")
    benign = load_jsonl("data/processed/benign_records.jsonl")
    rng.shuffle(bugs)
    rng.shuffle(benign)

    # Mixed sample: 10 bug + 10 benign
    mixed = bugs[:10] + benign[:10]
    rng.shuffle(mixed)

    # Bug-only ablation sample: 10 bugs (different ones from the mixed sample)
    abl = bugs[10:20]

    Path("data/processed").mkdir(parents=True, exist_ok=True)
    with open("data/processed/subsample_mixed_20.jsonl", "w") as f:
        for r in mixed:
            r.setdefault("gt_is_bug", True if not r["bug_id"].startswith("benign") else False)
            f.write(json.dumps(r) + "\n")
    with open("data/processed/subsample_bugs_10.jsonl", "w") as f:
        for r in abl:
            r.setdefault("gt_is_bug", True)
            f.write(json.dumps(r) + "\n")

    n_bug = sum(1 for r in mixed if r["gt_is_bug"])
    n_ben = sum(1 for r in mixed if not r["gt_is_bug"])
    print(f"Wrote subsample_mixed_20.jsonl (n={len(mixed)}: bugs={n_bug}, benign={n_ben})")
    print(f"Wrote subsample_bugs_10.jsonl (n={len(abl)})")


if __name__ == "__main__":
    main()

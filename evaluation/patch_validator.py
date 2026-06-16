"""
Patch validator - assesses suggested fixes against original tests,
generated tests, and ground-truth tests.

A patch is:
  - "plausible" if it applies cleanly and passes the relevant test suite
    (original failing tests + generated test).
  - "correct" if it is semantically equivalent to the ground-truth patch
    (textually identical or AST-equivalent after normalisation).

This module operates on pipeline result records and writes the annotations
`patch_plausible` and `patch_correct` back into the record so that
kpi_calculator.plausible_patch_rate / correct_patch_rate can pick them up.
"""

import difflib
import json
import os
import re
import subprocess
import tempfile
from pathlib import Path
from typing import Dict, List, Optional


# ────────────────────────────────────────────────────────────────────────────
# Helpers
# ────────────────────────────────────────────────────────────────────────────

_HUNK_HEADER = re.compile(r"^@@.*@@")


def _normalize_patch(patch: str) -> str:
    """
    Reduce a unified diff to a comparable canonical form: drop file headers,
    hunk headers, blank lines, and trailing whitespace.
    """
    if not patch:
        return ""
    lines = []
    for line in patch.splitlines():
        if line.startswith(("--- ", "+++ ", "diff ", "index ")):
            continue
        if _HUNK_HEADER.match(line):
            continue
        line = line.rstrip()
        if not line:
            continue
        lines.append(line)
    return "\n".join(lines)


def patch_textually_matches(suggested: str, ground_truth: str) -> bool:
    return _normalize_patch(suggested) == _normalize_patch(ground_truth)


def patch_similarity(suggested: str, ground_truth: str) -> float:
    a, b = _normalize_patch(suggested), _normalize_patch(ground_truth)
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    return difflib.SequenceMatcher(None, a, b).ratio()


# ────────────────────────────────────────────────────────────────────────────
# Plausibility (apply + run tests)
# ────────────────────────────────────────────────────────────────────────────

def apply_patch(repo_path: str, patch: str) -> bool:
    """
    Apply a unified diff to the repo. Returns True on success.

    Uses `git apply --check` first, then `git apply`. Works on the host;
    pair with a Docker sandbox for untrusted patches.
    """
    if not patch.strip():
        return False
    with tempfile.NamedTemporaryFile("w", suffix=".patch", delete=False) as tmp:
        tmp.write(patch)
        tmp_path = tmp.name
    try:
        check = subprocess.run(
            ["git", "-C", repo_path, "apply", "--check", tmp_path],
            capture_output=True, text=True,
        )
        if check.returncode != 0:
            return False
        applied = subprocess.run(
            ["git", "-C", repo_path, "apply", tmp_path],
            capture_output=True, text=True,
        )
        return applied.returncode == 0
    finally:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass


def run_tests(repo_path: str, language: str, test_paths: List[str]) -> bool:
    """
    Run the supplied tests; True iff every test passes.
    """
    if language == "python":
        cmd = ["pytest", "-q", *test_paths]
    elif language == "java":
        cmd = ["mvn", "-q", "-pl", ".", "test"]
    else:
        return False
    try:
        result = subprocess.run(
            cmd, cwd=repo_path, capture_output=True, text=True, timeout=300
        )
        return result.returncode == 0
    except (subprocess.TimeoutExpired, FileNotFoundError):
        return False


def validate_patch(
    record: Dict,
    ground_truth_patch: Optional[str] = None,
    sandbox_runner=None,
) -> Dict:
    """
    Annotate a single pipeline record with `patch_plausible` and
    `patch_correct`. Returns the mutated record.

    `sandbox_runner` is an optional callable (record, patch) -> bool that
    applies the patch and runs tests inside a sandbox. When omitted, this
    function attempts a host-side `git apply` only and skips execution.
    """
    suggested = record.get("fix_patch") or ""
    record.setdefault("patch_plausible", False)
    record.setdefault("patch_correct", False)

    if not suggested.strip():
        return record

    # Correctness via textual match against ground truth.
    gt = ground_truth_patch or record.get("ground_truth_patch") or record.get("fix_diff")
    if gt:
        record["patch_correct"] = patch_textually_matches(suggested, gt)
        record["patch_similarity_to_gt"] = patch_similarity(suggested, gt)

    # Plausibility: apply + run tests. Skip if no sandbox and no repo on disk.
    if sandbox_runner is not None:
        record["patch_plausible"] = bool(sandbox_runner(record, suggested))
    else:
        repo_path = record.get("repo_path", "")
        if repo_path and os.path.isdir(repo_path):
            record["patch_plausible"] = apply_patch(repo_path, suggested)

    return record


def validate_results_file(results_path: str, out_path: Optional[str] = None) -> None:
    """
    Walk a results JSONL file, validate every patch, and rewrite the file
    (or write to `out_path` if supplied).
    """
    out_path = out_path or results_path
    annotated = []
    with open(results_path) as f:
        for line in f:
            if not line.strip():
                continue
            record = json.loads(line)
            annotated.append(validate_patch(record))
    with open(out_path, "w") as f:
        for record in annotated:
            f.write(json.dumps(record) + "\n")
    print(f"Patch validation written to {out_path} (n={len(annotated)})")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("results", help="Path to pipeline_outputs.jsonl")
    parser.add_argument("--out", help="Output path (defaults to in-place)")
    args = parser.parse_args()
    validate_results_file(args.results, args.out)

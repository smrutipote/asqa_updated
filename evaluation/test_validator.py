"""
Test validator - measures the quality of generated tests.

Computes per-record:
  test_compiles           – test parses / imports cleanly
  test_executes           – test runs without an execution_error
  bug_reproduced          – test fails on the buggy revision
  fix_passes              – test passes on the fixed revision
  bug_repro_and_fix_pass  – both above are true (gold standard)
  flaky                   – multi-run divergence across N repeats

The "flaky" check is opt-in; it re-runs the test `n_flaky_runs` times in
the same sandbox and flags inconsistent outcomes.
"""

import ast
import json
import os
from typing import Callable, Dict, List, Optional


# ────────────────────────────────────────────────────────────────────────────
# Static checks
# ────────────────────────────────────────────────────────────────────────────

def python_parses(source: str) -> bool:
    if not source:
        return False
    try:
        ast.parse(source)
        return True
    except SyntaxError:
        return False


def java_looks_parseable(source: str) -> bool:
    """Cheap structural check: balanced braces + contains class/test."""
    if not source:
        return False
    return source.count("{") == source.count("}") and "class" in source


def test_compiles(record: Dict) -> bool:
    src = record.get("generated_test") or ""
    lang = (record.get("language") or "").lower()
    if lang == "python":
        return python_parses(src)
    if lang == "java":
        return java_looks_parseable(src)
    return bool(src.strip())


# ────────────────────────────────────────────────────────────────────────────
# Dynamic checks
# ────────────────────────────────────────────────────────────────────────────

def validate_test(
    record: Dict,
    sandbox_runner: Optional[Callable[[Dict, str], Dict]] = None,
    n_flaky_runs: int = 0,
) -> Dict:
    """
    Annotate a single record with test-quality flags.

    `sandbox_runner(record, commit) -> {exit_code, stdout, stderr}` is
    optional. When supplied it is called once for the buggy commit and
    once for the fixed commit (when `fixed_commit` is present).
    """
    record["test_compiles"] = test_compiles(record)
    record["test_executes"] = not record.get("execution_error")
    record["bug_reproduced"] = (
        record.get("test_passed_on_buggy") is False
        and record["test_executes"]
    )

    if sandbox_runner is not None and record.get("fixed_commit"):
        try:
            fixed_result = sandbox_runner(record, record["fixed_commit"])
            record["fix_passes"] = fixed_result.get("exit_code", 1) == 0
        except Exception as e:
            record["fix_passes"] = False
            record["fix_run_error"] = str(e)
    else:
        record.setdefault("fix_passes", None)

    record["bug_repro_and_fix_pass"] = bool(
        record["bug_reproduced"] and record.get("fix_passes")
    )

    if sandbox_runner is not None and n_flaky_runs > 1:
        outcomes = []
        for _ in range(n_flaky_runs):
            try:
                r = sandbox_runner(record, record.get("buggy_commit", ""))
                outcomes.append(r.get("exit_code", 1) == 0)
            except Exception:
                outcomes.append(None)
        record["flaky"] = len(set(o for o in outcomes if o is not None)) > 1
    else:
        record.setdefault("flaky", False)

    return record


def validate_results_file(
    results_path: str,
    out_path: Optional[str] = None,
    sandbox_runner: Optional[Callable] = None,
    n_flaky_runs: int = 0,
) -> None:
    out_path = out_path or results_path
    annotated = []
    with open(results_path) as f:
        for line in f:
            if not line.strip():
                continue
            record = json.loads(line)
            annotated.append(
                validate_test(record, sandbox_runner=sandbox_runner, n_flaky_runs=n_flaky_runs)
            )
    with open(out_path, "w") as f:
        for record in annotated:
            f.write(json.dumps(record) + "\n")
    print(f"Test validation written to {out_path} (n={len(annotated)})")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("results", help="Path to pipeline_outputs.jsonl")
    parser.add_argument("--out", help="Output path (defaults to in-place)")
    parser.add_argument("--flaky-runs", type=int, default=0)
    args = parser.parse_args()
    validate_results_file(args.results, args.out, n_flaky_runs=args.flaky_runs)

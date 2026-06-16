"""
Lightweight non-LLM baseline – diff-based heuristic classifier.

Predicts "bug" iff the diff:
  - touches a non-test/non-doc file, AND
  - adds or removes more than `min_changed_lines` real code lines.

Otherwise predicts "no bug" (benign change).

This baseline costs $0 and serves as a sanity floor: any LLM-based system
should beat it. It's also useful to demonstrate that BDR alone is a flawed
metric — this heuristic will get high BDR on all-positive datasets and
low precision on balanced ones.
"""

import re
import time
from typing import Dict


_DOC_EXT = re.compile(r"\.(md|rst|txt)$", re.I)
_TEST_PATH = re.compile(r"(/tests?/|test_|_test\.py$|Test\.java$)")


def _is_code_path(path: str) -> bool:
    return not (_DOC_EXT.search(path) or _TEST_PATH.search(path))


def run_diff_heuristic(bug_record: Dict, min_changed_lines: int = 3) -> Dict:
    state = dict(bug_record)
    state["pipeline_start_time"] = time.time()

    diff = state.get("diff", "")
    code_paths = []
    for m in re.finditer(r"^diff --git a/(\S+) b/\S+", diff, flags=re.M):
        if _is_code_path(m.group(1)):
            code_paths.append(m.group(1))

    added = sum(
        1 for line in diff.splitlines()
        if line.startswith("+") and not line.startswith("+++")
        and line.strip() not in ("+", "+ ", "+\t")
    )
    removed = sum(
        1 for line in diff.splitlines()
        if line.startswith("-") and not line.startswith("---")
        and line.strip() not in ("-", "- ", "-\t")
    )

    is_bug = bool(code_paths) and (added + removed) >= min_changed_lines

    state["bug_report"] = {
        "is_real_bug": is_bug,
        "severity": "medium" if is_bug else "low",
        "affected_method": "",
        "root_cause_hypothesis": "diff-heuristic baseline (no semantic analysis)",
        "reproduction_steps": [],
        "confidence": 0.5,
    }
    state["generated_test"] = ""
    state["fix_patch"] = ""
    state["fix_explanation"] = ""
    state["final_status"] = "completed"
    state["pipeline_end_time"] = time.time()
    state["total_cost_usd"] = 0.0
    state["agent_tokens"] = {}
    state["agent_json_valid"] = {}
    state["test_passed"] = None
    return state

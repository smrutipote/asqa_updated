"""
Benign / non-bug record builder.

Builds negative-control records for the ASQA evaluation. Without these,
"bug detection" is not a real classification task — a system can score
100% on bug-only data by always predicting "bug".

Categories of benign change (matching improvements.md Item #3):
  benign_refactor       – pure renames, extract method, code moves
  benign_doc_only       – docstring / README / comment edits
  benign_test_only      – additions or refactors inside test files only
  benign_format_only    – whitespace / formatting / imports reorder

Sources:
  1. Mine commits from the same repos used by BugsInPy/Defects4J/SWE-bench
     whose change-set fits one of the categories above (commit message
     conventional-commits prefixes + path filters).
  2. Optionally synthesize from existing bug records by inverting (using
     fixed_commit~1..fixed_commit which is the *fix* itself — those are
     correct changes by construction).

Records share the same schema as bug records, with:
  gt_is_bug = False
  benign_category = <category>
"""

import argparse
import json
import os
import re
import subprocess
from pathlib import Path
from typing import Dict, Iterable, Iterator, List, Optional, Tuple


# ────────────────────────────────────────────────────────────────────────────
# Heuristics
# ────────────────────────────────────────────────────────────────────────────

DOC_EXTS = {".md", ".rst", ".txt"}
TEST_PATH_FRAGMENTS = ("/tests/", "/test/", "test_", "_test.py", "Test.java")

REFACTOR_PREFIXES = ("refactor:", "refactor(", "chore:", "style:", "rename")
DOC_PREFIXES = ("docs:", "doc:", "docs(", "doc(")
TEST_PREFIXES = ("test:", "tests:", "test(")


def _changed_files(diff: str) -> List[str]:
    return re.findall(r"^diff --git a/(\S+) b/\S+", diff, flags=re.M)


def _is_doc_only(files: List[str]) -> bool:
    return bool(files) and all(Path(f).suffix.lower() in DOC_EXTS for f in files)


def _is_test_only(files: List[str]) -> bool:
    return bool(files) and all(
        any(frag in f for frag in TEST_PATH_FRAGMENTS) for f in files
    )


def _is_format_only(diff: str) -> bool:
    """
    True when every changed line, after collapsing all whitespace, is
    identical in '-' and '+' versions. Cheap formatter-change detector
    that tolerates re-flowed whitespace (black/ruff/clang-format).
    """
    def squash(s: str) -> str:
        return re.sub(r"\s+", "", s)

    minus, plus = [], []
    for line in diff.splitlines():
        if line.startswith("---") or line.startswith("+++"):
            continue
        if line.startswith("-"):
            minus.append(squash(line[1:]))
        elif line.startswith("+"):
            plus.append(squash(line[1:]))
    return bool(minus or plus) and sorted(minus) == sorted(plus)


def classify_benign(diff: str, message: str) -> Optional[str]:
    files = _changed_files(diff)
    if _is_doc_only(files):
        return "benign_doc_only"
    if _is_test_only(files):
        return "benign_test_only"
    if _is_format_only(diff):
        return "benign_format_only"
    msg = (message or "").lower()
    if any(msg.startswith(p) for p in REFACTOR_PREFIXES):
        return "benign_refactor"
    if any(msg.startswith(p) for p in DOC_PREFIXES) and _is_doc_only(files):
        return "benign_doc_only"
    if any(msg.startswith(p) for p in TEST_PREFIXES) and _is_test_only(files):
        return "benign_test_only"
    return None


# ────────────────────────────────────────────────────────────────────────────
# Mining commits
# ────────────────────────────────────────────────────────────────────────────

def git_log_oneline(repo_path: str, max_count: int = 5000) -> List[Tuple[str, str]]:
    out = subprocess.check_output(
        ["git", "-C", repo_path, "log", f"--max-count={max_count}", "--pretty=format:%H%x09%s"],
        text=True,
    )
    rows = []
    for line in out.splitlines():
        if "\t" in line:
            sha, msg = line.split("\t", 1)
            rows.append((sha, msg))
    return rows


def git_diff(repo_path: str, sha: str) -> str:
    try:
        return subprocess.check_output(
            ["git", "-C", repo_path, "show", "--no-color", "--format=", sha],
            text=True,
        )
    except subprocess.CalledProcessError:
        return ""


def mine_benign_records(
    repo_path: str,
    repo_name: str,
    language: str,
    max_count: int = 2000,
    per_category_cap: int = 50,
) -> Iterator[Dict]:
    counts: Dict[str, int] = {}
    for sha, msg in git_log_oneline(repo_path, max_count):
        diff = git_diff(repo_path, sha)
        if not diff:
            continue
        category = classify_benign(diff, msg)
        if category is None:
            continue
        if counts.get(category, 0) >= per_category_cap:
            continue
        counts[category] = counts.get(category, 0) + 1
        yield {
            "bug_id": f"benign_{repo_name}_{sha[:10]}_{category}",
            "source": f"benign:{repo_name}",
            "language": language,
            "repo_name": repo_name,
            "repo_path": repo_path,
            "buggy_commit": sha,
            "fixed_commit": sha,
            "diff": diff,
            "changed_files": _changed_files(diff),
            "bug_description": "",
            "failing_test": "",
            "split": "test",
            "gt_is_bug": False,
            "benign_category": category,
            "commit_message": msg,
        }


# ────────────────────────────────────────────────────────────────────────────
# CLI
# ────────────────────────────────────────────────────────────────────────────

def build_dataset(
    repos: Iterable[Tuple[str, str, str]],
    output_path: str,
    per_category_cap: int = 50,
    max_count: int = 2000,
) -> None:
    """
    repos: iterable of (repo_path, repo_name, language) tuples.
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    total = 0
    with open(output_path, "w") as f:
        for repo_path, repo_name, language in repos:
            if not os.path.isdir(repo_path):
                print(f"Skipping missing repo: {repo_path}")
                continue
            for record in mine_benign_records(
                repo_path, repo_name, language,
                max_count=max_count, per_category_cap=per_category_cap,
            ):
                f.write(json.dumps(record) + "\n")
                total += 1
    print(f"Wrote {total} benign records to {output_path}")


def add_bug_labels(in_path: str, out_path: Optional[str] = None) -> None:
    """Stamp `gt_is_bug=True` on every record in a bug JSONL file."""
    out_path = out_path or in_path
    rows = []
    with open(in_path) as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            r["gt_is_bug"] = True
            rows.append(r)
    with open(out_path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(f"Labelled {len(rows)} records as gt_is_bug=True in {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)

    mine = sub.add_parser("mine", help="Mine benign commits from repos")
    mine.add_argument("--repo", action="append", default=[],
                      help="Triple path:name:language (repeatable)")
    mine.add_argument("--out", default="./data/processed/benign_records.jsonl")
    mine.add_argument("--max-count", type=int, default=2000)
    mine.add_argument("--per-category-cap", type=int, default=50)

    label = sub.add_parser("label", help="Add gt_is_bug=True to a bug JSONL")
    label.add_argument("input")
    label.add_argument("--out")

    args = parser.parse_args()
    if args.cmd == "mine":
        triples = []
        for spec in args.repo:
            parts = spec.split(":")
            if len(parts) != 3:
                raise SystemExit(f"--repo expects path:name:language, got {spec!r}")
            triples.append(tuple(parts))
        build_dataset(triples, args.out,
                      per_category_cap=args.per_category_cap,
                      max_count=args.max_count)
    elif args.cmd == "label":
        add_bug_labels(args.input, args.out)

"""
Ablation builders for ASQA.

Each builder returns a *compiled* LangGraph instance that is a structural
variant of the full ASQA pipeline. The set matches Table B in
improvements.md:

  full                       – reference 5-agent pipeline (control)
  no_retry                   – disables the runner→test-generator retry edge
  no_runner                  – removes the Runner; Bug Reporter sees no exec
  no_bug_reporter            – Fix Suggester reads directly from earlier agents
  homogeneous_gpt            – all five nodes run on GPT-4.1-mini
  homogeneous_claude         – all five nodes run on Claude Sonnet 4
  no_structured_schema       – agents emit free-form text (parsed best-effort)

Use `build_ablation(name)` from `run_pipeline.py` or `run_ablations.py`.
"""

from typing import Callable, Dict

from langgraph.graph import StateGraph, END

from pipeline.state import ASQAState
from pipeline.graph import decide_after_runner
from pipeline.agents.code_reader import code_reader_node
from pipeline.agents.test_generator import test_generator_node
from pipeline.agents.runner import runner_node
from pipeline.agents.bug_reporter import bug_reporter_node
from pipeline.agents.fix_suggester import fix_suggester_node


# ────────────────────────────────────────────────────────────────────────────
# Node wrappers
# ────────────────────────────────────────────────────────────────────────────

def _skip_runner_node(state: ASQAState) -> dict:
    """No-Runner variant: short-circuit and pretend test couldn't run."""
    return {
        "test_passed": None,
        "test_output": "(runner ablated)",
        "test_exit_code": None,
        "execution_error": None,
    }


def _decide_no_retry(state: ASQAState) -> str:
    return "continue"


# ────────────────────────────────────────────────────────────────────────────
# Graph builders
# ────────────────────────────────────────────────────────────────────────────

def _build_full() -> "StateGraph":
    g = StateGraph(ASQAState)
    g.add_node("code_reader", code_reader_node)
    g.add_node("test_generator", test_generator_node)
    g.add_node("runner", runner_node)
    g.add_node("bug_reporter", bug_reporter_node)
    g.add_node("fix_suggester", fix_suggester_node)
    g.set_entry_point("code_reader")
    g.add_edge("code_reader", "test_generator")
    g.add_edge("test_generator", "runner")
    g.add_edge("bug_reporter", "fix_suggester")
    g.add_edge("fix_suggester", END)
    g.add_conditional_edges("runner", decide_after_runner,
                            {"retry": "test_generator", "continue": "bug_reporter"})
    return g.compile()


def _build_no_retry() -> "StateGraph":
    g = StateGraph(ASQAState)
    g.add_node("code_reader", code_reader_node)
    g.add_node("test_generator", test_generator_node)
    g.add_node("runner", runner_node)
    g.add_node("bug_reporter", bug_reporter_node)
    g.add_node("fix_suggester", fix_suggester_node)
    g.set_entry_point("code_reader")
    g.add_edge("code_reader", "test_generator")
    g.add_edge("test_generator", "runner")
    g.add_edge("runner", "bug_reporter")
    g.add_edge("bug_reporter", "fix_suggester")
    g.add_edge("fix_suggester", END)
    return g.compile()


def _build_no_runner() -> "StateGraph":
    g = StateGraph(ASQAState)
    g.add_node("code_reader", code_reader_node)
    g.add_node("test_generator", test_generator_node)
    g.add_node("skip_runner", _skip_runner_node)
    g.add_node("bug_reporter", bug_reporter_node)
    g.add_node("fix_suggester", fix_suggester_node)
    g.set_entry_point("code_reader")
    g.add_edge("code_reader", "test_generator")
    g.add_edge("test_generator", "skip_runner")
    g.add_edge("skip_runner", "bug_reporter")
    g.add_edge("bug_reporter", "fix_suggester")
    g.add_edge("fix_suggester", END)
    return g.compile()


def _build_no_bug_reporter() -> "StateGraph":
    g = StateGraph(ASQAState)
    g.add_node("code_reader", code_reader_node)
    g.add_node("test_generator", test_generator_node)
    g.add_node("runner", runner_node)
    g.add_node("fix_suggester", fix_suggester_node)
    g.set_entry_point("code_reader")
    g.add_edge("code_reader", "test_generator")
    g.add_edge("test_generator", "runner")
    g.add_edge("runner", "fix_suggester")
    g.add_edge("fix_suggester", END)
    return g.compile()


# ────────────────────────────────────────────────────────────────────────────
# Homogeneous model variants
#
# Implemented as runtime monkey-patches: the agent modules read their
# model from environment variables on each call, so we override those.
# ────────────────────────────────────────────────────────────────────────────

import os

def _set_homogeneous(backend: str) -> None:
    """Force every agent to use one backend by env vars."""
    os.environ["ASQA_FORCE_BACKEND"] = backend


def _build_homogeneous_gpt():
    _set_homogeneous("gpt")
    return _build_full()


def _build_homogeneous_claude():
    _set_homogeneous("claude")
    return _build_full()


def _build_no_structured_schema():
    """
    Variant where agents are asked for free-form text instead of JSON.
    The downstream parser becomes best-effort.

    Implementation note: this turns on a flag the agents check via env var.
    """
    os.environ["ASQA_NO_STRUCTURED"] = "1"
    return _build_full()


# ────────────────────────────────────────────────────────────────────────────
# Registry
# ────────────────────────────────────────────────────────────────────────────

ABLATIONS: Dict[str, Callable[[], "StateGraph"]] = {
    "full": _build_full,
    "no_retry": _build_no_retry,
    "no_runner": _build_no_runner,
    "no_bug_reporter": _build_no_bug_reporter,
    "homogeneous_gpt": _build_homogeneous_gpt,
    "homogeneous_claude": _build_homogeneous_claude,
    "no_structured_schema": _build_no_structured_schema,
}


def build_ablation(name: str):
    if name not in ABLATIONS:
        raise KeyError(f"Unknown ablation {name!r}. Choices: {list(ABLATIONS)}")
    return ABLATIONS[name]()

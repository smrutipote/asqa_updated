"""
Token and cost accounting for ASQA, per agent and per bug.

Provides a `track_call` helper that wraps a langchain chat model invocation
and records:
  input_tokens, output_tokens, cost_usd

Costs come from a small PRICEBOOK constant (USD per 1k tokens, updated as
needed). Numbers are stored on the ASQA state under `agent_tokens` keyed
by agent name and on a top-level `total_cost_usd`.
"""

from __future__ import annotations

import time
from contextlib import contextmanager
from typing import Any, Dict, Iterator


# USD per token. Constants are published per-1M-token rates, so divide by 1e6.
# Update the numerator when model prices change.
_PER_M = 1_000_000
PRICEBOOK: Dict[str, Dict[str, float]] = {
    "gpt-4.1-mini":             {"input": 0.40 / _PER_M, "output": 1.60 / _PER_M},
    "gpt-4o-mini":              {"input": 0.15 / _PER_M, "output": 0.60 / _PER_M},
    "gpt-4o":                   {"input": 2.50 / _PER_M, "output": 10.00 / _PER_M},
    "claude-sonnet-4-20250514": {"input": 3.00 / _PER_M, "output": 15.00 / _PER_M},
    "claude-haiku-4-5-20251001": {"input": 0.80 / _PER_M, "output": 4.00 / _PER_M},
    "claude-opus-4-7":          {"input": 15.00 / _PER_M, "output": 75.00 / _PER_M},
}


def _price_lookup(model_name: str) -> Dict[str, float]:
    if model_name in PRICEBOOK:
        return PRICEBOOK[model_name]
    for key, prices in PRICEBOOK.items():
        if key in model_name or model_name in key:
            return prices
    return {"input": 0.0, "output": 0.0}


def extract_usage(response: Any) -> Dict[str, int]:
    """
    Pull (input_tokens, output_tokens) from a langchain AIMessage,
    handling both OpenAI and Anthropic shapes.
    """
    meta = getattr(response, "usage_metadata", None) or {}
    if meta:
        return {
            "input": int(meta.get("input_tokens", 0)),
            "output": int(meta.get("output_tokens", 0)),
        }
    response_meta = getattr(response, "response_metadata", None) or {}
    token_usage = response_meta.get("token_usage") or response_meta.get("usage") or {}
    return {
        "input": int(token_usage.get("prompt_tokens") or token_usage.get("input_tokens") or 0),
        "output": int(token_usage.get("completion_tokens") or token_usage.get("output_tokens") or 0),
    }


def record_call(
    state: Dict,
    agent_name: str,
    model_name: str,
    response: Any,
    elapsed: float,
) -> None:
    """
    Update `state['agent_tokens'][agent_name]` and `state['total_cost_usd']`
    in place.
    """
    usage = extract_usage(response)
    prices = _price_lookup(model_name)
    cost = usage["input"] * prices["input"] + usage["output"] * prices["output"]

    state.setdefault("agent_tokens", {})
    bucket = state["agent_tokens"].setdefault(
        agent_name, {"input": 0, "output": 0, "cost_usd": 0.0, "latency_s": 0.0, "calls": 0}
    )
    bucket["input"] += usage["input"]
    bucket["output"] += usage["output"]
    bucket["cost_usd"] += cost
    bucket["latency_s"] += elapsed
    bucket["calls"] += 1

    state["total_cost_usd"] = state.get("total_cost_usd", 0.0) + cost


@contextmanager
def track(state: Dict, agent_name: str, model_name: str) -> Iterator[Dict]:
    """
    Context manager that times an LLM call and records usage.

    Usage:
        with track(state, "code_reader", "gpt-4.1-mini") as box:
            box["response"] = model.invoke(messages)
    """
    box: Dict[str, Any] = {"response": None}
    start = time.time()
    try:
        yield box
    finally:
        elapsed = time.time() - start
        if box["response"] is not None:
            record_call(state, agent_name, model_name, box["response"], elapsed)


def merge_into_state(
    state: Dict,
    agent_name: str,
    model_name: str,
    response: Any,
    elapsed: float,
) -> Dict[str, Any]:
    """
    Return a partial-state update that merges this agent's token/cost stats
    onto the running `agent_tokens` map and `total_cost_usd` total carried
    in `state`. Use this from a LangGraph node where mutating `state` would
    be lost during the merge step.
    """
    merged_tokens = dict(state.get("agent_tokens") or {})
    scratch = {"agent_tokens": merged_tokens, "total_cost_usd": state.get("total_cost_usd", 0.0)}
    record_call(scratch, agent_name, model_name, response, elapsed)
    return {
        "agent_tokens": scratch["agent_tokens"],
        "total_cost_usd": scratch["total_cost_usd"],
    }


@contextmanager
def track_node(state: Dict, agent_name: str, model_name: str) -> Iterator[Dict]:
    """
    LangGraph-friendly tracker.

    Usage inside an agent node:
        with track_node(state, "code_reader", "gpt-4.1-mini") as box:
            box["response"] = model.invoke(messages)
        # box["update"] is a partial-state dict to merge into the node's
        # return value. It carries agent_tokens and total_cost_usd.
    """
    box: Dict[str, Any] = {"response": None, "update": {}}
    start = time.time()
    try:
        yield box
    finally:
        elapsed = time.time() - start
        if box["response"] is not None:
            box["update"] = merge_into_state(state, agent_name, model_name, box["response"], elapsed)

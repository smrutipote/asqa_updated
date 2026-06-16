"""
Stronger baseline – multi-step prompting with the SAME model used end-to-end.

This is a fairer comparator than the single mega-prompt baselines: it asks
the model to perform analysis, test generation, execution-feedback
reflection, bug reporting, and fix suggestion in *separate* turns while
sharing intermediate state. Inspired by AgentCoder / Self-Refine style
sequential prompting, but with no agent-role specialisation, no model
heterogeneity, and no retry loop driven by an external runner.

Use this baseline to isolate the contribution of multi-agent
specialisation in ASQA vs. plain multi-step prompting.
"""

import json
import os
import random
import time
from typing import Dict, Optional

from pipeline.docker.sandbox import run_test_in_sandbox


def _strip_fences(text: str) -> str:
    text = text.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[1]
        if text.endswith("```"):
            text = text[:-3]
    return text.strip()


def _safe_json(text: str) -> Dict:
    try:
        return json.loads(_strip_fences(text))
    except json.JSONDecodeError:
        return {}


def _call_with_retry(model, messages, label: str, max_retries: int = 3):
    for attempt in range(max_retries):
        try:
            return model.invoke(messages)
        except Exception as e:
            if attempt == max_retries - 1:
                raise
            wait = 2 ** attempt + random.uniform(0, 1)
            print(f"    [{label}] retry in {wait:.1f}s: {e}")
            time.sleep(wait)


def run_multistep_prompting(
    bug_record: Dict,
    backend: str = "gpt",
    model_name: Optional[str] = None,
) -> Dict:
    """
    Run a sequential-prompt baseline:
      Step 1 – analyse diff and pick risky methods
      Step 2 – generate a test
      Step 3 – execute it in the sandbox (feedback loop, 1 retry)
      Step 4 – produce bug report
      Step 5 – produce fix patch

    The same model handles every step (homogeneous, no role specialisation).
    """
    state = dict(bug_record)
    state["pipeline_start_time"] = time.time()
    state["final_status"] = "pending"
    state["agent_tokens"] = {}

    if backend == "gpt":
        from langchain_openai import ChatOpenAI
        model = ChatOpenAI(
            model=model_name or "gpt-4.1-mini",
            temperature=0,
            api_key=os.getenv("OPENAI_API_KEY"),
        )
    elif backend == "claude":
        from langchain_anthropic import ChatAnthropic
        model = ChatAnthropic(
            model=model_name or "claude-sonnet-4-20250514",
            temperature=0,
            api_key=os.getenv("ANTHROPIC_API_KEY"),
        )
    else:
        raise ValueError(f"Unknown backend: {backend}")

    diff = state.get("diff", "")
    language = state.get("language", "python")

    try:
        # ── Step 1: analyse diff ───────────────────────────────────────────
        analysis_msg = [
            {"role": "system", "content": "You are a careful code reviewer. Return ONLY JSON."},
            {"role": "user", "content":
             f"Diff:\n{diff}\n\nReturn JSON: "
             "{\"risky_methods\":[{\"name\":..,\"file\":..,\"reason\":..}],\"summary\":..}"},
        ]
        a = _call_with_retry(model, analysis_msg, "analysis")
        state["risk_analysis"] = _safe_json(a.content)

        # ── Step 2: generate test ──────────────────────────────────────────
        test_msg = [
            {"role": "system", "content": "You are an expert test engineer. Return ONLY the raw test file."},
            {"role": "user", "content":
             f"Language: {language}\nAnalysis: {json.dumps(state['risk_analysis'])}\n"
             f"Diff:\n{diff}\n\nWrite a complete test file that exposes the bug."},
        ]
        t = _call_with_retry(model, test_msg, "test")
        state["generated_test"] = _strip_fences(t.content)
        if language == "python":
            state["test_filename"] = f"test_multistep_{state.get('bug_id', '')}.py"
        else:
            state["test_filename"] = f"TestMultistep{state.get('bug_id','').replace('_','').title()}.java"

        # ── Step 3: execute + reflect (1 retry) ────────────────────────────
        for attempt in range(2):
            try:
                sandbox = run_test_in_sandbox(
                    repo_path=state.get("repo_path", ""),
                    test_file_content=state["generated_test"],
                    test_filename=state["test_filename"],
                    language=language,
                    buggy_commit=state.get("buggy_commit", ""),
                )
            except Exception as e:
                sandbox = {"exit_code": 1, "stdout": "", "stderr": str(e)}
            state["test_exit_code"] = sandbox.get("exit_code")
            state["test_output"] = (sandbox.get("stdout") or "") + (sandbox.get("stderr") or "")
            state["test_passed"] = state["test_exit_code"] == 0
            if state["test_exit_code"] == 0 or attempt == 1:
                break
            reflect_msg = [
                {"role": "system", "content": "Fix the test based on the failure output. Return ONLY the raw test file."},
                {"role": "user", "content":
                 f"Previous test:\n{state['generated_test']}\n\nOutput:\n{state['test_output']}"},
            ]
            r = _call_with_retry(model, reflect_msg, "reflect")
            state["generated_test"] = _strip_fences(r.content)
            state["retry_count"] = state.get("retry_count", 0) + 1

        # ── Step 4: bug report ─────────────────────────────────────────────
        report_msg = [
            {"role": "system", "content": "You are a QA engineer. Return ONLY JSON."},
            {"role": "user", "content":
             f"Diff:\n{diff}\nAnalysis:{json.dumps(state['risk_analysis'])}\n"
             f"Test output:\n{state['test_output']}\n"
             "Return JSON: {is_real_bug, severity, affected_method, "
             "root_cause_hypothesis, reproduction_steps, confidence}"},
        ]
        b = _call_with_retry(model, report_msg, "report")
        state["bug_report"] = _safe_json(b.content)

        # ── Step 5: fix patch ──────────────────────────────────────────────
        fix_msg = [
            {"role": "system", "content": "You are a senior engineer. Return ONLY JSON."},
            {"role": "user", "content":
             f"Diff:\n{diff}\nBug report:{json.dumps(state['bug_report'])}\n"
             "Return JSON: {fix_patch, fix_explanation, confidence}"},
        ]
        f = _call_with_retry(model, fix_msg, "fix")
        fix = _safe_json(f.content)
        state["fix_patch"] = fix.get("fix_patch", "")
        state["fix_explanation"] = fix.get("fix_explanation", "")

        state["final_status"] = "completed"

    except Exception as e:
        state["error_message"] = str(e)
        state["final_status"] = "failed"

    state["pipeline_end_time"] = time.time()
    return state

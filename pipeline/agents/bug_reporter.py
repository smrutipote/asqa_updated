"""
Agent 4 — Bug Reporter

Synthesizes all evidence (diff, risk analysis, test execution, etc.) into
a structured bug report.

Model: GPT-4.1-mini (Azure OpenAI)
"""

import json
import os
from langchain_core.messages import SystemMessage, HumanMessage
from pipeline.state import ASQAState
from pipeline.agents._json_utils import parse_json_response
from evaluation.cost_tracker import track_node


def bug_reporter_node(state: ASQAState) -> dict:
    """
    Generate a structured bug report based on all pipeline data.

    Args:
        state: Current ASQAState dict with all agent results so far

    Returns:
        Partial state update dict with bug_report and final_status
    """
    from langchain_openai import ChatOpenAI

    model = ChatOpenAI(
        model="gpt-4.1-mini",
        temperature=0,
        api_key=os.getenv("OPENAI_API_KEY"),
    )

    system_prompt = """You are a senior QA engineer writing a formal bug report.

You have access to:
1. The original git diff
2. A risk analysis of the changed code
3. The result of running a test against the buggy version

Your job is to determine:
- Whether this is a genuine bug (not a false positive)
- Its severity
- The most likely root cause
- Clear reproduction steps

Return ONLY valid JSON. No preamble. No markdown code fences. Schema:

{
  "is_real_bug": <true | false>,
  "severity": "<critical | high | medium | low>",
  "affected_method": "<fully qualified method name>",
  "root_cause_hypothesis": "<one paragraph, be specific>",
  "reproduction_steps": ["<step 1>", "<step 2>", ...],
  "confidence": <float 0.0-1.0>
}"""

    risk_analysis = state.get("risk_analysis")
    user_message = f"""Diff:
{state.get("diff", "")}

Risk analysis:
{json.dumps(risk_analysis, indent=2) if risk_analysis else ""}

Test execution result:
- Test passed on buggy version: {state.get("test_passed")}
- Exit code: {state.get("test_exit_code")}
- Output:
{state.get("test_output", "")}

Bug description (if available):
{state.get("bug_description", "")}"""

    with track_node(state, "bug_reporter", "gpt-4.1-mini") as box:
        box["response"] = model.invoke([
            SystemMessage(content=system_prompt),
            HumanMessage(content=user_message),
        ])

    try:
        bug_report = parse_json_response(box["response"].content)
        json_valid = True
    except Exception:
        bug_report = None
        json_valid = False

    if not json_valid:
        update = {
            "bug_report": None,
            "final_status": "failed",
            "agent_json_valid": {**(state.get("agent_json_valid") or {}), "bug_reporter": False},
        }
        update.update(box["update"])
        return update

    # Determine final_status
    is_real_bug = bug_report.get("is_real_bug", False)
    test_passed = state.get("test_passed")

    if is_real_bug and test_passed == False:
        final_status = "bug_found"
    elif is_real_bug and test_passed == True:
        final_status = "bug_found_test_weak"
    else:
        final_status = "no_bug"

    update = {
        "bug_report": bug_report,
        "final_status": final_status,
        "agent_json_valid": {**(state.get("agent_json_valid") or {}), "bug_reporter": True},
    }
    update.update(box["update"])
    return update

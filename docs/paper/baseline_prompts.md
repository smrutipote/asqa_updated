# Baseline Prompts (verbatim)

This appendix releases the prompt templates used by the four baselines
in §V-B. Each is reproduced exactly as the implementation issues it so
that reviewers and follow-up work can reproduce the comparison without
running the code.

The single-agent and multi-step prompts share a small set of
conventions:

- All agents are instructed to return JSON-only or raw-code-only.
- Temperature is 0 across every model call.
- Tests are written to a temp file inside the same sandbox image used
  by ASQA (`pipeline/docker/Dockerfile.sandbox`).
- The diff-heuristic baseline has no LLM and therefore no prompt; its
  rule is reproduced as pseudo-code below for completeness.

---

## 1. Single-agent GPT-4.1-mini (single-prompt mega-baseline)

**File:** `baselines/single_agent_gpt4o.py`

**System message**

```
You are a senior software engineer doing autonomous QA on a code diff.
For ONE diff you will produce, in a single JSON response:
  - a short risk analysis (which methods are risky and why)
  - a complete runnable test file that exposes the bug
  - a structured bug report
  - a unified-diff patch that would fix the root cause

Return ONLY JSON with this exact schema:
{
  "risk_analysis": {"risky_methods":[...], "summary":"..."},
  "generated_test": "<raw test file>",
  "bug_report": {"is_real_bug": bool, "severity": "...",
                 "affected_method": "...", "root_cause_hypothesis": "...",
                 "reproduction_steps": ["..."], "confidence": <0..1>},
  "fix_patch": "<unified diff>",
  "fix_explanation": "<plain English>"
}
No preamble. No markdown fences.
```

**User message**

```
Language: {language}
Bug description (may be empty): {bug_description}

Diff:
{diff}
```

---

## 2. Single-agent Claude Sonnet 4

**File:** `baselines/single_agent_claude.py`

Identical system and user messages as (1), only the API client
changes. The same JSON schema is enforced.

---

## 3. Multi-step prompting (homogeneous, sequential)

**File:** `baselines/multistep_prompting.py`

A fairer multi-step baseline. The same model performs five sequential
turns; intermediate outputs are passed forward via plain JSON. Backend
is configurable (`gpt` or `claude`); both variants share the prompts
below.

### Step 1 — Risk analysis

**System**

```
You are a careful code reviewer. Return ONLY JSON.
```

**User**

```
Diff:
{diff}

Return JSON:
{"risky_methods":[{"name":..,"file":..,"reason":..}],"summary":..}
```

### Step 2 — Test generation

**System**

```
You are an expert test engineer. Return ONLY the raw test file.
```

**User**

```
Language: {language}
Analysis: {risk_analysis_json}
Diff:
{diff}

Write a complete test file that exposes the bug.
```

### Step 3 — Execution and reflection

The sandbox runner executes the test (one retry, identical sandbox
image to ASQA). On failure, the reflection prompt is issued:

**System**

```
Fix the test based on the failure output. Return ONLY the raw test file.
```

**User**

```
Previous test:
{previous_test}

Output:
{test_output}
```

### Step 4 — Bug report

**System**

```
You are a QA engineer. Return ONLY JSON.
```

**User**

```
Diff:
{diff}
Analysis: {risk_analysis_json}
Test output:
{test_output}

Return JSON: {is_real_bug, severity, affected_method,
              root_cause_hypothesis, reproduction_steps, confidence}
```

### Step 5 — Fix patch

**System**

```
You are a senior engineer. Return ONLY JSON.
```

**User**

```
Diff:
{diff}
Bug report: {bug_report_json}

Return JSON: {fix_patch, fix_explanation, confidence}
```

This baseline isolates the contribution of *agent-role specialisation*
and *model heterogeneity* in ASQA: it has multi-step decomposition
and an execution-feedback turn, but no role specialisation and no
heterogeneity.

---

## 4. Diff heuristic (non-LLM floor)

**File:** `baselines/diff_heuristic.py`

No prompts. The classifier is:

```
predict_bug iff:
  diff touches at least one non-doc, non-test file AND
  total added + removed code lines >= 3
```

This baseline costs $0 per record. It is included to demonstrate that
BDR alone is a flawed metric: on bug-only data, even a constant
"predict bug" rule reaches 100% BDR while having zero specificity. The
inclusion of `gt_is_bug = False` benign controls in our test split is
what makes this baseline (and the over-sensitive single-prompt GPT
baseline) finally distinguishable from a useful classifier.

---

## Reproduction

Running every baseline on the test split:

```bash
python run_baselines.py gpt4o
python run_baselines.py claude
python run_baselines.py multistep
python run_baselines.py diff_heuristic
```

Each writes a paired JSONL to `evaluation/results/baseline_*_outputs.jsonl`.
The statistical-test driver consumes pairs by `bug_id` ordering:

```bash
python -m evaluation.statistical_tests \
    evaluation/results/pipeline_outputs.jsonl \
    evaluation/results/baseline_multistep_outputs.jsonl \
    --out evaluation/results/stat_tests_asqa_vs_multistep.json
```

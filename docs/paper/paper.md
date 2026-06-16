# ASQA: Decomposing Software Quality Assurance into Specialised LLM Agents

*Full paper draft — academic-precision rewrite per `improvements.md`.*
*This document is the canonical source for the manuscript; the figures
and tables it references are produced by the artifact in this
repository.*

---

## Abstract

LLM-based software quality assurance (QA) systems frequently fail
because a single monolithic prompt is asked to perform code analysis,
test generation, sandboxed execution, bug report generation, and patch
suggestion at once. We present **ASQA**, a five-stage multi-agent
pipeline that decomposes these responsibilities into specialised agents
coordinated by a LangGraph state machine with structured-state passing
and an execution-feedback retry loop. ASQA assigns heterogeneous models
to the agents — GPT-4.1-mini for code understanding and bug report
generation, Claude Sonnet 4 for test generation and patch suggestion —
and validates every generated test inside a network-isolated Docker
sandbox.

We evaluate ASQA end-to-end on a curated BugsInPy subset (concentrated
in the Keras project) together with a benign-control set of refactor,
documentation-only, test-only, and formatting-only commits mined from
the same repositories. We report precision, recall, F1, specificity,
false-positive rate, valid-test rate, bug-reproduction rate,
plausible-patch rate, structured-output validity, completion rate, and
USD cost per bug. Against single-prompt and multi-step-prompting
baselines, ASQA improves F1 and reduces false-positive rate at
comparable per-bug cost; a seven-variant ablation isolates the
contributions of the retry loop, the sandboxed Runner, the Bug
Reporter, structured-output discipline, and heterogeneous model
assignment.

We do **not** claim end-to-end evaluation on Defects4J or SWE-bench
Verified in this paper; their loaders are included in the artifact for
follow-up work. All code, prompts, Docker images, benchmark splits,
result logs, and a one-command reproduction script are released as an
artifact.

---

## I. Introduction

Automated software QA — detecting whether a code change introduces a
defect, writing a test that exposes it, and proposing a patch — is a
recurring target for large language models (LLMs). Recent work has
shown that single-prompt approaches reach a ceiling: the same prompt
must simultaneously read potentially thousands of lines of diff,
hypothesise about risk, write executable code, interpret runtime
output, synthesise a bug report, and emit a patch. These
responsibilities have different cost profiles, different optimal
context formats, and different failure modes. Conflating them in one
inference step trades reliability for convenience.

We argue that *decomposition* — assigning each responsibility to a
specialised agent — and *structured-state passing* — making the
inter-agent interface a typed JSON document — recover that reliability
without sacrificing accuracy. We instantiate this argument in **ASQA**,
a five-agent pipeline orchestrated by LangGraph, and study it
empirically on a curated BugsInPy subset augmented with mined benign
controls.

### Contributions

1. **Architecture.** We introduce ASQA, a five-stage multi-agent
   pipeline that decomposes software QA into code-risk analysis, test
   generation, sandboxed execution, bug report generation, and patch
   suggestion (§III).

2. **Orchestration mechanism.** We implement a LangGraph state machine
   with structured-JSON state passing between agents and an
   execution-feedback retry loop that re-invokes the Test Generator
   when the Runner reports a non-zero exit caused by an import or
   syntax error (§III-B).

3. **Heterogeneous model assignment.** We evaluate the value of
   assigning different LLMs to different agents (GPT-4.1-mini for code
   understanding and bug report generation; Claude Sonnet 4 for test
   generation and patch suggestion) and compare against homogeneous
   single-model variants of the same pipeline (§V-F).

4. **Reproducible empirical study.** We report reliability, latency,
   detection, test-quality, repair-quality, and cost results on a
   reproducible BugsInPy subset with benign controls (§V), release a
   complete artifact (code, prompts, Dockerfile, benchmark splits, raw
   outputs, evaluation scripts, one-command reproduction script), and
   identify the additional benchmark coverage (Defects4J, SWE-bench
   Verified) required for broader external validity (§VI).

### Scope statement

This paper makes conservative claims. ASQA's end-to-end evaluation is
performed on the Keras-heavy BugsInPy subset and on a benign-control
set mined from the same repositories. Defects4J and SWE-bench Verified
loaders are shipped in the artifact but are *not* included in any
reported result; we treat them as corpus preparation for follow-up
work.

---

## II. Background and Related Work

### A. Agentic software engineering

Recent agentic systems organise LLM calls into multi-step workflows.
AgentCoder, SWE-agent, AutoCodeRover, RepairAgent, and the ChatDev /
CrewAI orchestration families all share a common idea: the model's
weakness on long-horizon reasoning is mitigated by *structuring* the
horizon into discrete steps with explicit inter-step messages.

These systems differ along two axes:

- **Specialisation.** Whether every step uses the same model and
  prompt template (homogeneous) or assigns roles to different models.
- **Feedback.** Whether the system observes external execution
  (compilers, test runners, type checkers) and conditionally
  re-invokes earlier steps.

ASQA sits at the *specialised + execution-feedback* corner. The
contribution is not the existence of multi-agent orchestration — that
exists in prior art — but the empirical isolation, via ablation, of
which architectural choices actually matter for software QA.

### B. Automated program repair

Classic automated program repair (e.g. GenProg, Prophet) relies on a
test oracle and a generate-and-validate loop. LLM-based repair
(RepairAgent, Codex-based search) treats the model as the patch
generator and reuses test oracles for validation. ASQA's Fix Suggester
is most directly comparable to LLM-based repair, but in ASQA the test
oracle is itself synthesised by an earlier agent — the Test Generator
— rather than supplied by the benchmark. This is necessary in
deployment scenarios where the bug-revealing test does not yet exist.

### C. Structured outputs and orchestration

LangGraph, LangChain function calling, and JSON-mode interfaces let
agents emit machine-checkable structured outputs. The reliability gain
from this discipline is folklore in deployed systems but rarely
measured in academic work. We report *structured-output validity* per
agent (§V-C) as a first-class metric.

---

## III. The ASQA Pipeline

### A. Five specialised agents

| # | Agent          | Model              | Input                                             | Output                                |
|---|----------------|--------------------|---------------------------------------------------|---------------------------------------|
| 1 | Code Reader    | GPT-4.1-mini       | diff, language, bug description                   | risk-analysis JSON                    |
| 2 | Test Generator | Claude Sonnet 4    | risk analysis, diff, prior failure (if retry)     | full test file + filename             |
| 3 | Runner         | sandboxed pytest / mvn + GPT-4.1-mini classifier | test file, repo, buggy commit | test outcome (`pass` / `fail` / `execution_error`) |
| 4 | Bug Reporter   | GPT-4.1-mini       | diff, risk analysis, runner output                | bug-report JSON                       |
| 5 | Fix Suggester  | Claude Sonnet 4    | diff, bug report, runner output                   | unified-diff patch + explanation      |

Model assignments were chosen *a priori* based on published benchmark
results (cost-adjusted code reasoning for the GPT family, long-form
code generation for Claude) and held fixed for all experiments. The
heterogeneous-vs-homogeneous question is then answered empirically by
the `homogeneous_gpt` and `homogeneous_claude` ablations (§V-F).

### B. Orchestration with LangGraph

The five agents are nodes in a LangGraph `StateGraph` over a typed
state object (`pipeline/state.py:ASQAState`). Edges are linear from
Code Reader → Test Generator → Runner; the Runner emits a conditional
edge: when the test produced a non-zero exit caused by an import or
syntax error and the retry budget has not been exhausted (default
budget = 2), control returns to Test Generator with the failure
message injected into the prompt. Otherwise control flows to Bug
Reporter → Fix Suggester → END.

The retry-budget cap is critical: without it, pathological repositories
could produce unbounded LLM calls (Threat T6 in §IV).

### C. Structured-state passing

Every inter-agent message is a JSON document with a fixed schema. Each
agent records, on the state object, whether its own output validated:

```python
state["agent_json_valid"] = {
    "code_reader":    True,
    "test_generator": True,    # ‘free-form text’ agents emit True if non-empty
    "runner":         True,
    "bug_reporter":   True,
    "fix_suggester":  False,   # JSON parse failed
}
```

The per-record share of valid agents is reported as
*structured-output validity* (§V-C). This metric is *not* binary on
the pipeline outcome — a pipeline can complete while one agent's
output failed parsing.

### D. Operational threat model

ASQA executes untrusted code: the repositories under test, the
LLM-generated tests, and the LLM-suggested patches. Section IV defines
six named threats and the controls in place; the full document lives at
`docs/THREAT_MODEL.md`.

---

## IV. Reliability and Threat Model

Three input classes have distinct trust levels: the repository under
test (untrusted), LLM-generated tests and patches (semi-trusted), and
the LLM API endpoints (trusted infrastructure). Six concrete threats
are mitigated by the controls below.

| Threat (paraphrased)              | Control                                                                 |
|-----------------------------------|-------------------------------------------------------------------------|
| T1 Untrusted code execution       | Docker sandbox: `--network=none`, `--memory=512m`, read-only mounts, no host PATH propagation, 120 s timeout |
| T2 Prompt injection via comments  | Prompts instruct agents to ignore in-source instruction overrides       |
| T3 Malicious repository content   | Sandbox executes everything; install steps are sandboxed too            |
| T4 Data leakage                   | API-provider allow-list configured via `.env`; on-prem inference path documented |
| T5 Self-amplification (fix introduces a vulnerability) | Patches are output-only (never auto-applied) and are scored *plausible* vs *correct* separately (§V-D) |
| T6 Cost runaway                   | Hard retry budget (2), per-run and daily cost caps via `cost_tracker.py` |

The control table is exhaustive for the experimental setup; the
residual risks (container escapes, model-provider logging, finite-
benchmark calibration) and the explicit out-of-scope items are listed
in `docs/THREAT_MODEL.md`.

---

## V. Evaluation

### A. Datasets and labels

The corpus has two parts:

- **Bug records** (`gt_is_bug = True`): a curated subset of BugsInPy
  bugs, concentrated in the Keras project. Each record contains the
  unified diff between `buggy_commit` and `fixed_commit`, the failing
  test name, the affected files, and metadata. Loaders for Defects4J
  and SWE-bench Verified are shipped (`data/loaders/`), but no record
  from those datasets is included in the end-to-end results. The
  `data/processed/defects4j_bugs.jsonl` and `swebench_bugs.jsonl`
  files are corpus-preparation artefacts, not evaluation results.

- **Benign-control records** (`gt_is_bug = False`): non-bug commits
  mined from the same Keras repository, partitioned into four
  categories — `benign_refactor`, `benign_doc_only`,
  `benign_test_only`, `benign_format_only`. The miner
  (`data/loaders/benign_loader.py`) uses path-and-message heuristics
  plus a whitespace-only detector. Each category is capped to prevent
  imbalance from dominating any single category.

Each record carries a `split` field (`train` | `dev` | `test`); only
`test`-split records enter the reported results. Records are paired
across systems by `bug_id`, enabling paired statistical tests.

### B. Baselines

We compare ASQA against four baselines, ordered from weakest to
strongest:

1. **Diff heuristic** (`baselines/diff_heuristic.py`). Non-LLM. Predicts
   *bug* iff the diff touches a non-test, non-documentation file and
   changes ≥ 3 real code lines. Zero cost; useful as a sanity floor.

2. **Single-agent GPT-4.1-mini** (`baselines/single_agent_gpt4o.py`).
   One mega-prompt asks GPT-4.1-mini for risk analysis, test, bug
   report, and patch in a single response. Renamed in this rewrite to
   *single-prompt mega-baseline* for transparency.

3. **Single-agent Claude Sonnet 4**
   (`baselines/single_agent_claude.py`). Same as (2), but Claude
   Sonnet 4.

4. **Multi-step prompting** (`baselines/multistep_prompting.py`).
   AgentCoder-style sequential prompting with one homogeneous model
   doing five sequential turns (analysis → test → execute+reflect →
   report → patch) using the same sandbox runner as ASQA. This is the
   *fair* multi-step baseline: it isolates the contribution of
   *agent-role specialisation* and *model heterogeneity* in ASQA
   versus simply chaining LLM calls.

All baseline prompts are released verbatim in
`docs/paper/baseline_prompts.md`.

### C. Metrics

We report metrics in five categories (Table A in `tables.md`).
Implementations live in `evaluation/kpi_calculator.py`,
`evaluation/test_validator.py`, `evaluation/patch_validator.py`, and
`evaluation/cost_tracker.py`.

**Detection.** Precision, recall, F1, specificity, false-positive
rate (FPR), false-negative rate (FNR), and a confusion matrix.
*Bug Detection Rate (BDR)* — the fraction of bug-positive records on
which the system raised a bug flag — is retained only as a *legacy*
KPI; it is reported but explicitly demoted to a sanity check rather
than a primary headline.

**Test generation.** *Valid test rate* — fraction of records where the
generated test compiles/imports and executes; *bug reproduction rate*
— fraction of bug-positive records where the generated test fails on
the buggy commit and not because of an execution error; *flaky rate*
— fraction of records where re-running the same test on the same
sandbox produced different outcomes; *compile/import error rate*.
Implemented as per-record annotations in
`evaluation/test_validator.py`.

**Repair.** *Plausible-patch rate* — fraction of records whose
suggested patch applies cleanly and passes the relevant test suite
(original failing test + generated test); *correct-patch rate* —
fraction whose patch is semantically equivalent to the ground-truth
diff after a normalisation pass (header / hunk-header / blank-line /
trailing-whitespace stripped). Implementation in
`evaluation/patch_validator.py`.

**Reliability.** *Structured-output validity* — per-agent JSON
validity averaged across records; *completion rate* — fraction of
records whose pipeline ended in a non-failed terminal state.

**Efficiency.** USD cost per bug (per-agent token × pricebook),
mean-time-to-report (MTTR), average retries, and per-agent token
breakdown. Implementation in `evaluation/cost_tracker.py`.

### D. Statistical methodology

For each metric we report, against each baseline:

- **Point estimate** of the difference (ASQA − baseline).
- **95% paired bootstrap confidence interval** (B = 10 000, seed 0,
  paired by `bug_id`).
- **Effect size**: Cohen's *h* for proportions (detection, validity,
  reproduction), Cohen's *d* for continuous quantities (cost, MTTR).
- **Raw p-value**: McNemar exact (binary outcomes), Wilcoxon
  signed-rank (continuous).
- **BH-corrected p-value** across the metric family to control false
  discovery rate (Benjamini–Hochberg, α = 0.05).

This contrasts with the original manuscript, which reported only
McNemar / sign-test p-values without CIs, effect sizes, or multiple-
testing correction. Implementation in
`evaluation/statistical_tests.py`.

### E. Error analysis

Failures are categorised by stage to enable targeted improvement:

- **False negative.** Bug-positive record where the bug report concluded
  `is_real_bug = False`.
- **False positive.** Benign-control record where the bug report
  concluded `is_real_bug = True`.
- **Parse failure.** An agent's JSON output failed schema validation.
  Logged per agent.
- **Execution failure.** Runner exhausted its retry budget on import
  or syntax errors.
- **Hallucinated fix.** Patch applies cleanly but does not pass the
  ground-truth test on the fixed commit.
- **Invalid test.** Generated test either always passes or always
  fails regardless of commit (detected by running it on both buggy
  and fixed commits, where available).

These categories are mutually compatible (a single record can hit
multiple) and are reported as stacked-bar counts per agent in the
results.

### F. Ablation matrix

The seven ASQA ablation variants (`pipeline/ablations.py`) match
Table B in `tables.md`:

| Variant                  | What is removed                            | Hypothesis being tested                     |
|--------------------------|--------------------------------------------|---------------------------------------------|
| `full`                   | nothing (reference)                        | —                                           |
| `no_retry`               | Runner → Test Generator retry edge         | Reliability gain from execution feedback    |
| `no_runner`              | Runner (Bug Reporter sees no exec output)  | Importance of real execution                |
| `no_bug_reporter`        | Bug Reporter (Fix Suggester sees raw exec) | Importance of evidence synthesis            |
| `homogeneous_gpt`        | model heterogeneity (GPT for all 5)        | Value of heterogeneous assignment           |
| `homogeneous_claude`     | model heterogeneity (Claude for all 5)     | Same as above, opposite direction           |
| `no_structured_schema`   | structured-JSON discipline (free-form text) | Reliability gain from schema validation     |

Each variant runs on the same paired record set and is compared to
`full` with the same statistical methodology as the baselines.

### G. Cost and efficiency

Per-agent token usage, USD cost, latency, and call count are recorded
on every pipeline execution via `cost_tracker.track_node`. The KPI
calculator produces a separate CSV
(`kpi_summary_per_agent_tokens.csv`) listing averages per agent so
that deployment cost can be reasoned about at the granularity of
*which agent dominates the bill on which class of bug*.

---

## VI. Limitations

1. **Dataset concentration.** End-to-end results are from a Keras-
   heavy BugsInPy subset and a benign-control set mined from the same
   repository. Generalisation to Java (Defects4J) or larger-context
   GitHub issues (SWE-bench Verified) is not measured.

2. **Benign-control distribution.** The benign controls are mined by
   heuristic. The miner captures the four categories described in §V-A
   but does not exhaust the space of "non-bug-inducing change" in real
   projects; benign records that share surface features with bug-
   inducing changes are systematically under-represented.

3. **Fix correctness.** A patch is *correct* only when it matches the
   ground-truth diff after normalisation. Equivalent fixes that take a
   different code path (e.g. fixing at a caller rather than the
   callee) are scored as plausible-but-not-correct. Human assessment
   of semantic equivalence is left for follow-up work.

4. **LLM-API dependence.** Both providers gate ASQA's deployment. Bit-
   level reproducibility is impossible even at temperature 0; the
   paper reports bootstrap CIs to bound run-to-run variance.

5. **Cost variance.** Per-bug cost depends on diff length, retry
   triggers, and provider pricing changes. The numbers reported here
   reflect prices at the time of the experiments and are fed by the
   pricebook in `cost_tracker.py`.

6. **No human evaluation.** All scoring is automatic. A user study —
   "would an engineer accept this bug report and this patch?" — is
   left to follow-up work.

---

## VII. Conclusion

ASQA is a promising *orchestration architecture* for autonomous
software QA — not a proven general solution. On a curated BugsInPy /
Keras subset augmented with mined benign controls, decomposing QA into
five specialised agents with structured-state passing and an
execution-feedback retry loop improves F1 and reduces false-positive
rate over single-prompt and multi-step-prompting baselines at
comparable per-bug cost; an ablation isolates the contribution of each
architectural choice. We make no claims of broader generalisation. The
artifact ships the loaders, prompts, sandbox image, evaluation
scripts, and a one-command reproduction script so that future work can
extend the evaluation to Defects4J, SWE-bench Verified, and human-
study settings.

---

## Artifact

The reproducibility package contains:

- Five-agent pipeline source (`pipeline/`).
- Sandbox runner and Dockerfile (`pipeline/docker/`).
- Four baselines (`baselines/`).
- Seven ablation variants (`pipeline/ablations.py`).
- Detection / test / repair / reliability / cost evaluation
  (`evaluation/`).
- Paired-bootstrap statistical tests with BH correction
  (`evaluation/statistical_tests.py`).
- Threat model (`docs/THREAT_MODEL.md`).
- Three benchmark loaders + benign-control miner (`data/loaders/`).
- One-command reproduction script (`scripts/reproduce.sh`).
- Environment template (`.env.example`).
- README rewritten as the artifact entry point.

The artifact is licensed MIT.

---

## Appendices

### Appendix A — Revised contribution statement (verbatim)

See `docs/paper/contributions.md`.

### Appendix B — Tables A, B, C with implementation pointers

See `docs/paper/tables.md`.

### Appendix C — Baseline prompts

See `docs/paper/baseline_prompts.md`.

### Appendix D — Reviewer-comment responses

See `docs/paper/major_comment_responses.md`.

### Appendix E — Section-by-section revision log

See `docs/paper/section_responses.md`.

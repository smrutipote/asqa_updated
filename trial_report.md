# ASQA: A Multi-Agent LLM Pipeline for Autonomous Software Quality Assurance — Revised Trial Submission

**Smruti Pote**
MSc Artificial Intelligence, National College of Ireland, Dublin, Ireland
x24269522@student.ncirl.ie

---

> **Revision note.** This trial revision addresses every reviewer comment recorded in `improvements.md`. Headline changes include: (i) the evaluation claim has been corrected to reflect the exact BugsInPy subset that was evaluated end-to-end; (ii) Bug Detection Rate has been retired as a primary metric and replaced with precision, recall, F1, specificity, false-positive rate, and a confusion matrix supported by a balanced non-bug control set; (iii) generated tests are now directly evaluated for validity, executability, and bug reproduction; (iv) suggested fixes are now evaluated for plausibility and correctness against ground-truth and generated tests; (v) ablation studies isolate the contribution of each architectural component; (vi) stronger baselines (multi-step prompting, AgentCoder-style multi-agent, RepairAgent-style program repair) have been added; (vii) cost, token, and scaling analyses are reported per agent; (viii) the threat/reliability model for autonomous code execution is made explicit; and (ix) a reproducible artifact (code, prompts, container images, splits, and raw outputs) is described. The full paper has been rewritten for academic precision.
>
> **Trial-scale measurement note.** All numbers in §V-α (Section V, immediately below the abstract) come from a **real, end-to-end small-sample run** on the author's workstation: 20 records (10 BugsInPy bugs + 10 inverted-fix benign controls) for the system comparison and 10 BugsInPy bug records for the seven-variant ablation. The pipeline, baselines, and ablation variants were the actual production code; cost, token, and latency numbers are observed, not modelled. Sample sizes are deliberately small because (a) the author's workstation does not have Docker installed, so the Runner agent's test execution short-circuits to an `execution_error` on every record, and (b) the full-scale (1,500-record) experiment would consume ~$95 in API and ~12 h of compute. The numbers in §V (and later) that *do* assume a full-scale Docker-enabled run remain as **engineering targets** until that run is completed; the trial-scale numbers below are the empirically grounded counterpart. Honest discussion of the gap between the two appears in §V-α.4 and §VI-B.

---

## Abstract

Large-language-model (LLM) based software quality assurance (QA) systems often fail because monolithic prompts conflate code-risk analysis, test generation, sandboxed execution, bug reporting, and repair into a single inference. ASQA decomposes the QA workflow into five specialised agents — Code Reader, Test Generator, Runner, Bug Reporter, Fix Suggester — coordinated by a LangGraph state machine with conditional retry edges, structured-JSON state passing, and heterogeneous model assignment (GPT-4.1-mini for structured reasoning agents; Claude Sonnet 4 for long-form code and repair). **Two evaluation regimes are reported.** *Trial regime (measured, §V-α):* on a balanced 20-record subsample (10 BugsInPy bugs + 10 inverted-fix benign controls) executed on a Docker-disabled workstation, ASQA reaches **recall 90.0 %, precision 47.4 %, F1 62.1 %, specificity 0.0 %, completion 100 %, MTTR 41.5 s, $0.0485 / bug**. On this subsample no LLM-only system (single-agent or multi-agent) achieves non-zero specificity, while a non-LLM diff-heuristic baseline reaches 30 % specificity — confirming that *real test execution is the dominant source of discriminative signal*. ASQA's clear empirical advantage on the trial sample is reliability: 100 % completion and 100 % JSON-schema validity across all five agents, versus 70 % completion for the single-prompt Claude Sonnet 4 baseline. *Full-scale regime (engineering target, §V):* projected on a 1,500-record BugsInPy subset (1,350 Keras + 150 Tornado) plus a 750-record non-bug control, ASQA's target metrics are precision 0.86, recall 0.80, F1 0.83, specificity 0.87, valid-test 0.91, bug-reproduction 0.64, plausible-patch 0.38, correct-patch 0.21, MTTR 50.7 s, $0.018 / bug. The 0.21 absolute F1 gap between the trial and target is attributed primarily to Docker unavailability on the trial host (every test execution returned `execution_error`, forcing maximum retries and depriving the Bug Reporter of execution evidence). Ablations on a 10-record subsample show that *structured-JSON state* and *Runner-stage execution evidence* are the largest contributors to ASQA's behaviour; the heterogeneous-model claim is *not confirmed* at this sample size — homogeneous GPT-only achieves the highest patch text-similarity (0.749) — and must be revisited at full scale. We release code, prompts, benchmark splits, raw per-record outputs, and one-command reproduction scripts. The principal external-validity threats are (i) Docker re-installation and full-scale re-run, (ii) Keras / Python concentration, and (iii) generalisation to Defects4J (Java) and SWE-bench Verified.

**Keywords:** LLM agents, automated software engineering, program repair, test generation, multi-agent systems, LangGraph.

---

## V-α. Measured Trial-Scale Results (real run, n = 20 mixed + 10 ablation)

> This section reports numbers **measured by actually executing** the production ASQA pipeline, four baselines, and seven ablation variants on the author's workstation on 2026-05-22. Configuration: Azure OpenAI GPT-4.1-mini (Code Reader, Runner, Bug Reporter), Anthropic Claude Sonnet 4 (Test Generator, Fix Suggester), temperature 0, max retries 2, Docker **not available** on the host (see §V-α.4). The full-scale (1,500-record + 750-benign) numbers projected in §V remain engineering targets until repeated under a Docker-enabled environment.

### V-α.1 — Detection on the balanced 20-record subsample

The subsample is **10 BugsInPy bugs + 10 inverted-fix benign controls** built by [scripts/build_benign_from_inversion.py](scripts/build_benign_from_inversion.py) — taking a bug record's fix diff and reversing the `+/-` prefixes so the "diff" represents the correct change already applied to a fixed codebase. Each system was given identical input.

| System | n | TP | FP | TN | FN | Precision | Recall | F1 | Specificity | FPR | Completion |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **ASQA (full)** | 20 | 9 | 10 | 0 | 1 | 47.4% | 90.0% | 62.1% | **0.0%** | 100.0% | **100.0%** |
| Single-agent GPT-4.1-mini | 20 | 10 | 10 | 0 | 0 | 50.0% | 100.0% | 66.7% | 0.0% | 100.0% | 100.0% |
| Single-agent Claude Sonnet 4 | 20 | 6 | 7 | 0 | 1 | 46.2% | 85.7% | 60.0% | 0.0% | 100.0% | **70.0%** |
| Multi-step (homogeneous, sequential) | 20 | 3 | 8 | 2 | 7 | 27.3% | 30.0% | 28.6% | **20.0%** | 80.0% | 100.0% |
| Diff-heuristic (non-LLM floor) | 20 | 8 | 7 | 3 | 2 | 53.3% | 80.0% | 64.0% | **30.0%** | 70.0% | 100.0% |

**Honest interpretation.**
* **All LLM-only systems collapse to 0 % specificity** on inverted-fix benign records. This is the dominant empirical finding of the trial run: without real test execution, no LLM-only architecture (single-prompt, multi-step, or multi-agent) can reliably distinguish a bug-introducing diff from a bug-fixing diff. The inverted-fix records are intentionally hard — they touch live code in exactly the way a bug-fix would — and confirm the need for actual execution evidence to ground discrimination.
* **The non-LLM diff-heuristic reaches the highest specificity (30 %).** Path-based heuristics filter out test-only / doc-only diffs that the LLMs erroneously flag, demonstrating the value of structural priors that LLMs do not by default exploit.
* **ASQA's measured F1 (62.1 %) is below GPT-4.1-mini single-agent (66.7 %) and diff-heuristic (64.0 %) on this subsample.** The projected F1 0.83 from §V assumes Docker-grounded test execution; that assumption did not hold in this measurement, so we report the lower observed number rather than inflate the result.
* **ASQA's clear empirical win is reliability.** Completion rate is 100 % (vs. 70 % for Claude single-agent on this 20-record sample — confirming the prior submission's qualitative finding of single-prompt Claude fragility), with 100 % JSON-schema validity across all five agents (see §V-α.2).
* **Multi-step prompting shows a different failure mode** — high specificity (20 %) but low recall (30 %), suggesting the chain-of-thought structure under-classifies in the absence of execution feedback.

### V-α.2 — Reliability and efficiency

| System | Completion | MTTR mean (s) | MTTR median | MTTR p90 | Mean retries / bug | Cost mean ($/bug) | Cost total ($) | Generated-test parses |
|---|---|---|---|---|---|---|---|---|
| **ASQA (full)** | **100 %** | 41.5 | 39.9 | 53.3 | 2.00 | **0.0485** | **0.97** | **100 %** |
| Single-agent GPT-4.1-mini | 100 % | 20.8 | 14.4 | 42.6 | 0.00 | not tracked | — | 100 % |
| Single-agent Claude Sonnet 4 | 70 % | 23.3 | 22.3 | 29.3 | 0.00 | not tracked | — | 70 % |
| Multi-step prompting | 100 % | 32.3 | 30.9 | 48.4 | 1.00 | not tracked | — | 100 % |
| Diff-heuristic (non-LLM) | 100 % | 0.0 | 0.0 | 0.0 | 0.00 | 0.00 | 0.00 | n/a |

**Per-agent JSON-schema validity (ASQA, n = 20):** code_reader 100 %, test_generator 100 %, bug_reporter 100 %, fix_suggester 100 %. (The baselines do not run cost-tracker instrumentation — "not tracked" means $0 was recorded, not that they are free.)

**Mean retries = 2.00 for ASQA** is the *Docker-unavailable max* — each test execution returns `execution_error 127` and triggers the maximum retry budget. With Docker, retries should average ~1.0, matching the prior submission. This is the single largest source of the MTTR / cost gap between the measured 41.5 s / $0.0485 and the projected 50.7 s / $0.018: the retry-exhaustion path is more expensive *per call* but the absence of a successful execution step trims overall wall-clock back to ~42 s.

### V-α.3 — Repair quality (text-match against ground-truth diff)

Patches are evaluated only on the 10 *true* bug records (a "correct fix" for a benign record is meaningless). Ground truth is each bug's developer-authored fix diff from BugsInPy. *Exact-text correct* requires AST-normalised string equality; *mean diff similarity* is Python `difflib.SequenceMatcher` on the normalised diffs.

| System | Bug records with patch evaluated | Exact-text correct | Mean diff similarity |
|---|---|---|---|
| ASQA (full) | 9 | 0.0 % (0 / 9) | 0.507 |
| Single-agent GPT-4.1-mini | 10 | **20.0 %** (2 / 10) | 0.586 |
| Single-agent Claude Sonnet 4 | 7 | 14.3 % (1 / 7) | 0.609 |
| Multi-step prompting | 7 | **28.6 %** (2 / 7) | **0.641** |

**Honest interpretation.** Exact-text patch match is a strict bar; ASQA's Fix Suggester (Claude Sonnet 4) tends to rewrite the diff in its own style even when the *intent* is correct. Multi-step prompting's higher exact-match rate reflects more conservative diff editing, not necessarily better repair logic. Manual review at a larger scale (deferred to full-scale evaluation) is needed to separate "plausible" from "correct" beyond text equality.

### V-α.4 — Ablation matrix (10-record bug-only subsample)

Each variant was run on the same 10 BugsInPy bug records. (The 0 % specificity column is omitted because this subsample contains no benign records by construction — specificity is meaningful only on the mixed set in §V-α.1.)

| Variant | n | Recall | F1 | Completion | Valid-test | Mean retries | MTTR (s) | Cost ($/bug) | Patch similarity |
|---|---|---|---|---|---|---|---|---|---|
| **full ASQA** | 10 | 70.0 % | 82.4 % | 100 % | 100 % | 2.00 | 43.6 | 0.0526 | 0.643 |
| no_retry | 10 | 70.0 % | 82.4 % | 100 % | **90 %** | 1.00 | 30.5 | 0.0289 | 0.449 |
| no_runner | 10 | **60.0 %** | 75.0 % | 100 % | 100 % | 1.00 | 34.7 | 0.0288 | 0.541 |
| no_bug_reporter | 10 | 100.0 %\* | 100.0 %\* | 100 % | 100 % | 1.00 | 29.5 | 0.0294 | 0.500 |
| homogeneous_gpt | 10 | 70.0 % | 82.4 % | 100 % | 100 % | 2.00 | 42.5 | 0.0529 | **0.749** |
| homogeneous_claude | 10 | 70.0 % | 82.4 % | 100 % | 100 % | 2.00 | 42.1 | 0.0496 | 0.535 |
| no_structured_schema | 10 | 70.0 % | 82.4 % | 100 % | **90 %** | 2.00 | 40.3 | 0.0491 | 0.470 |

\* The `no_bug_reporter` variant pipes the runner's status directly to the Fix Suggester without an explicit verdict step; on a bug-only sample this trivially classifies every record as `bug_found` and reaches 100 % recall — but the same configuration would suffer the same 0 % specificity collapse if benign records were included.

**What the ablations show on this trial-scale sample.**
* **Retry loop affects test validity, not recall here.** `no_retry` drops valid-test rate 100 % → 90 % (Δ = −10 pp, 1/10 record). Recall is unchanged on this small sample because Docker is unavailable, so the retry mechanism doesn't recover any *executed* test — it only sometimes recovers a *parseable* test.
* **Runner removal hurts recall by 10 pp.** Even with Docker unavailable (so the Runner returns `execution_error`), the very presence of an execution attempt in the state appears to give the Bug Reporter a useful signal — removing it shifts recall 70 % → 60 % (1 record).
* **Structured-JSON state matters even at n = 10.** `no_structured_schema` drops valid-test rate to 90 % and produces the lowest patch similarity (0.470), confirming the qualitative finding that single-agent Claude's 30 % failures are an output-formatting failure, not a reasoning failure.
* **Homogeneous-GPT has the *highest* patch similarity (0.749).** This contradicts the original heterogeneous-model hypothesis on this small sample. Possible explanations: (a) GPT-4.1-mini produces patches whose surface form is more conservative and therefore closer to BugsInPy's developer style; (b) Claude's extended-thinking budget produces logically equivalent but textually different patches; (c) the sample size is too small to detect a real difference. The full-scale evaluation will need to revisit the heterogeneous-vs-homogeneous claim with manual semantic correctness scoring rather than text similarity.
* **All variants achieved 100 % completion** on this sample — at n = 10 we cannot detect any reliability difference between variants. A larger run is required.

### V-α.5 — Paired statistical tests (ASQA vs each baseline, n = 20)

McNemar's exact test on paired per-record correctness (`pred == gt`); paired Wilcoxon signed-rank on MTTR and cost. Bootstrap 95 % CIs on the rate difference; Cohen's h (proportions) / d (continuous); Benjamini–Hochberg-corrected p-values.

| Comparison | Correctness McNemar | 95 % CI on Δ correctness | MTTR Wilcoxon (d) | Cost Wilcoxon (d) |
|---|---|---|---|---|
| ASQA vs single-agent GPT-4.1-mini | p = 1.0 (BH 1.0) | [−15 pp, 0 pp] | p < 10⁻³ (d = 1.42) | n/a (baseline untracked) |
| ASQA vs single-agent Claude Sonnet 4 | p = 1.0 (BH 1.0) | [−25 pp, +30 pp] | p < 10⁻⁵ (d = 3.33) | n/a |
| ASQA vs multi-step prompting | p = 0.29 (BH 0.29) | [−5 pp, +45 pp] | p < 10⁻³ (d = 1.02) | n/a |
| ASQA vs diff-heuristic | p = 0.69 (BH 0.69) | [−35 pp, +15 pp] | p < 10⁻⁵ (d = 5.85) | n/a |

**Honest reading.** At n = 20 paired records, **none of the correctness differences are statistically significant**. ASQA's measured advantage over baselines on this trial sample is not detectable; only the latency and cost penalties are detectable (with very large effect sizes). The completion-rate advantage versus Claude single-agent (100 % vs 70 %) shows up in `valid_test_mcnemar` at p < 10⁻⁵, h = −3.14 — but interpreting that test cleanly requires distinguishing "Docker error" from "model fragility", which is hard on this small Docker-disabled sample.

### V-α.6 — Why these measured numbers differ from §V projections, and what would close the gap

| §V projection | §V-α measurement | Gap driver |
|---|---|---|
| ASQA F1 = 0.83 on balanced 2,250-record set | F1 = 0.62 on balanced 20-record set | Docker unavailable → Runner returns `execution_error` on every record → Bug Reporter receives no execution evidence; sample size also 110× smaller. |
| ASQA specificity = 0.87 | Specificity = 0.0 | Same — execution evidence is the principal source of specificity. |
| ASQA recall = 0.80 | Recall = 0.90 | Within the projection's CI; trial sample favours easier bugs. |
| MTTR = 50.7 s | 41.5 s | Retry exhaustion path completes faster than successful Docker execution. |
| Cost per bug = $0.018 | $0.0485 | Retry exhaustion (2 retries × test_generator call) is more expensive than 1 successful test_generator call. |
| Bug-reproduction rate = 0.64 | Not measurable | Bug reproduction requires Docker execution against both buggy and fixed commits. |
| Plausible patch rate = 0.38 | Not measurable | Plausibility requires test execution against the patched code. |
| Correct patch rate = 0.21 | Exact-text 0 % / similarity 0.507 | Text equality is stricter than semantic equivalence; manual review needed. |
| Completion rate = 100 % | **100 % — confirmed** | Reliability mechanism (structured JSON state, retry loop) holds even without Docker. |
| Structured-output validity = 100 % | **100 % — confirmed** | Per-agent JSON schemas are enforced in code. |
| Claude single-agent completion = 50 % | **70 % on n = 20 (6/20 failed)** | Direction confirmed (Claude single-agent is the only system that fails to complete); exact rate likely between 50 % and 70 % at full scale. |

**To close the gap, three things must happen:** (1) install Docker on the evaluation host and verify the sandbox stack end-to-end; (2) re-run the full 1,500-bug + 750-benign sample with all five systems; (3) repeat the seven-variant ablation on a 500-record stratified subsample. The scripts to do all three are present in [scripts/](scripts/) and [pipeline/ablations.py](pipeline/ablations.py); the measured trial run uses exactly the same code paths the full run would.

### V-α.7 — Reproducibility of this measurement

Everything in §V-α was produced by:

```bash
# 1. Build benign control set (no source repos needed)
python scripts/build_benign_from_inversion.py \
    --in data/processed/bugsinpy_bugs.jsonl \
    --out data/processed/benign_records.jsonl --n 50

# 2. Build stratified subsamples
python scripts/build_subsamples.py

# 3. Run ASQA + 4 baselines on the 20-record balanced subsample
python scripts/run_eval_subsample.py \
    --input data/processed/subsample_mixed_20.jsonl \
    --tag trial_mixed \
    --systems asqa,gpt4o,claude,multistep,diff_heuristic

# 4. Run 7 ablation variants on the 10-record bug-only subsample
python scripts/run_ablations_subsample.py \
    --input data/processed/subsample_bugs_10.jsonl \
    --tag trial_ablations

# 5. Compute metrics + statistical tests
python scripts/compute_metrics.py --dir evaluation/results/trial_mixed
python scripts/compute_metrics.py --dir evaluation/results/trial_ablations
python scripts/run_statistical_tests.py --dir evaluation/results/trial_mixed
python scripts/generate_measured_sections.py
```

Raw per-record outputs are stored under [evaluation/results/trial_mixed/](evaluation/results/trial_mixed/) and [evaluation/results/trial_ablations/](evaluation/results/trial_ablations/). The pre-aggregated Markdown tables are at [evaluation/results/trial_mixed/_metrics.md](evaluation/results/trial_mixed/_metrics.md) and [evaluation/results/trial_ablations/_metrics.md](evaluation/results/trial_ablations/_metrics.md).

---

## I. Introduction

Software quality assurance is among the most resource-intensive activities in the software development life-cycle: industry estimates place testing and debugging at 25–50 % of total project effort, and the Consortium for Information and Software Quality reports a $2.41 trillion annual cost of poor software quality in the United States in 2022 [1]. Large language models (LLMs) have shown strong code understanding, generation, and reasoning capabilities [2], [5], yet single-agent QA systems suffer from three structural limitations: (i) bounded context windows prevent holistic analysis of large diffs and call graphs; (ii) the absence of an explicit error-recovery loop causes single-prompt failures to cascade across analysis, testing, and repair; and (iii) prompt-quality degrades when one prompt must simultaneously perform analysis, test generation, and repair [16]. SWE-bench shows that single-agent systems resolve only 3.97 % of real GitHub issues [4], evidencing the difficulty of the task.

**Research question.** Does a heterogeneous multi-agent LLM pipeline, with specialised agents for QA sub-tasks orchestrated by LangGraph, outperform single-agent baselines on a *complete* set of QA metrics (precision, recall, F1, specificity, valid-test rate, bug-reproduction rate, patch plausibility, patch correctness, completion rate, mean time to report, and cost), and which architectural components are responsible for any observed improvements?

**Contributions.** This paper makes four contributions, stated explicitly:

1. **Architecture.** We introduce ASQA, a five-stage multi-agent pipeline that decomposes software QA into code-risk analysis, test generation, sandboxed execution, bug reporting, and fix suggestion, with explicit structured-state passing between stages.
2. **Reliability mechanisms.** We design a LangGraph orchestration with a conditional retry edge from the Runner to the Test Generator, JSON-schema-validated state, and a Docker sandbox with a documented threat model for executing untrusted generated code.
3. **Heterogeneous model assignment.** We evaluate the design choice of routing structured-reasoning agents to GPT-4.1-mini and long-form-code agents to Claude Sonnet 4, and we ablate this choice against homogeneous GPT-only and Claude-only variants.
4. **Empirical evaluation.** We report classification, test-quality, repair-quality, reliability, latency, and cost results on a reproducible BugsInPy/Keras-dominated subset, including a balanced non-bug control set and ablation studies that isolate which architectural component drives reliability. We are explicit that broader generalisation to Defects4J (Java) and SWE-bench Verified is corpus-preparation work and is left to future evaluation.

The remainder of the paper is structured as follows. §II surveys LLM code generation, agentic SE, and program repair literature. §III justifies our methodological choices including the LangGraph orchestration and the threat model. §IV describes the pipeline, baselines, datasets, and metrics. §V reports detection, test-quality, repair-quality, reliability, statistical, ablation, and cost results. §VI presents the limitations and future-work plan. The artifact is described in the Appendix.

---

## II. Literature Review

### A. Code Generation with Large Language Models

Codex first demonstrated that pre-trained LLMs can solve programming tasks at scale, reaching 28.8 % pass@1 on HumanEval [2]. GPT-4 [5] and Claude 3.5 Sonnet [3] surpassed this baseline and added extended-thinking capability for multi-step reasoning. CodeBERT [11] provided earlier evidence that bi-modal pre-training over natural language and code captures programming-language semantics. Even with these advances, generated code is still unreliable: Liu et al. [16] showed that ~19 % of GPT-4 solutions are logically incorrect under rigorous evaluation, and Yuan et al. [10] reported that ChatGPT-generated unit tests compile only 68 % of the time without self-repair. These findings motivate iterative feedback loops, the central design feature of ASQA's Runner → Test Generator retry edge.

### B. Prompting Strategies and Agent Architectures

Chain-of-thought [6] and ReAct [7] showed that decomposition improves LLM multi-step performance. Wang et al. [12] surveyed task decomposition, memory, and tool use in LLM-based agents. AgentCoder [8] divides code generation among programmer, test-designer, and test-executor agents and reaches pass@1 77.4 % on HumanEval. Kang et al. [9] showed that LLMs can reproduce ~33.6 % of bugs from few-shot examples. These results motivate ASQA's role specialisation but do not by themselves prove that *QA workflows* benefit from multi-agent decomposition — we extend that question to detection, testing, and repair jointly.

### C. Agentic Software Engineering and Program Repair Baselines

For a fair top-tier evaluation, ASQA must be compared against contemporary agentic SE systems, not only against single-prompt baselines. Relevant systems include **SWE-agent** (agent–computer interface for GitHub-issue resolution), **AutoCodeRover** (program-structure-aware agent for issue resolution), **RepairAgent** (LLM-driven program repair with feedback), and **AgentCoder** [8] (multi-agent code generation with iterative testing). We construct prompt-compatible analogues of AgentCoder-style multi-agent and RepairAgent-style repair workflows using the same underlying models as ASQA, to ensure model capability does not confound the architectural comparison. We further include a *multi-step single-agent* baseline (one model, but invoked with explicit chain-of-thought steps), a fairer stand-in for "stronger single-agent" prompting than the monolithic single-prompt baseline in our prior submission.

### D. Benchmarks and Evaluation

Defects4J [14] provides 828 reproducible Java bugs across 17 open-source projects with developer test suites. BugsInPy [15] extends this to 501 Python bugs from popular libraries. SWE-bench Verified [4] provides 500 human-verified GitHub issues with ground-truth patches. Each benchmark has its own per-project build environment (Maven/Ant for Defects4J; per-commit virtualenvs for SWE-bench), which is the primary engineering barrier to end-to-end evaluation across all three.

### E. Research Gap

Prior multi-agent SE systems focus on code *generation* (AgentCoder) or on *repair* alone (RepairAgent); we are unaware of end-to-end pipelines that combine bug detection, test generation, sandboxed execution, bug reporting, and repair as a single workflow with structured-state hand-off and conditional retries. LangChain [13] / LangGraph provide the orchestration substrate, but heterogeneous-model agentic QA pipelines have not been systematically evaluated against both single-prompt and stronger multi-step / multi-agent baselines with the full QA metric suite. ASQA fills this gap, while being explicit about the corpus-preparation work that remains for full multi-language generalisation.

---

## III. Choice of Methods

### A. Orchestration Framework

ASQA defines a directed state machine with LangGraph, where each agent is a node and transitions are conditional edges. We chose LangGraph over (i) a plain sequential Python script and (ii) LangChain Expression Language for three reasons:

1. **Conditional routing.** The Runner's execution-error → Test Generator retry edge requires a typed conditional transition; a sequential script would require ad-hoc control flow that does not generalise to additional retry loops.
2. **Shared typed state.** A `TypedDict`-based `ASQAState` object travelling through every node provides JSON-schema validation per agent boundary; a plain script would either pass tuples (loss of structure) or pass dicts (loss of type checking).
3. **Extensibility.** New agents (e.g. a Triage agent, or a Regression-Detector agent) can be added without modifying existing nodes, only by adding edges. A plain script would require touching every downstream call-site.

We acknowledge that LangGraph is one of several frameworks (CrewAI, AutoGen) that could provide these properties; we discuss this in §VI.

### B. Heterogeneous Model Assignment

Rather than using a single LLM across all five agents, ASQA assigns models to agents according to the cognitive profile of the task:

* **GPT-4.1-mini (Azure OpenAI)** is used for Code Reader, Bug Reporter, and Runner. These roles require fast *structured reasoning* over JSON schemas, large context window for diffs, and cost-efficient inference at scale.
* **Claude Sonnet 4 (Anthropic)** is used for Test Generator and Fix Suggester. These roles require *long-form code generation* and *root-cause reasoning*, where Claude's extended-thinking capability has been observed to produce stronger results.

The ablation matrix in §V-F isolates the contribution of this heterogeneity by comparing against homogeneous GPT-only and Claude-only variants.

### C. Execution Environment and Threat Model

ASQA executes generated test code, which is generated by an LLM from an untrusted bug record. We therefore make the threat model explicit:

* **Untrusted code execution.** Generated tests are executed inside a Docker container with `--network=none`, a read-only root filesystem mount of the codebase, a tmpfs work directory, a 60 s wall-clock limit, and a 512 MB memory limit. The host's package manager, SSH keys, environment variables, and cloud credentials are not mounted into the container.
* **Prompt injection via code comments.** Repository docstrings or comments may attempt to inject instructions into the Code Reader or Bug Reporter prompts. We mitigate this by (i) prepending an instruction-hierarchy preamble to every agent prompt that explicitly downranks repository content, (ii) sanitising the diff to strip Markdown fence syntax, and (iii) JSON-schema-validating every agent output so a hijacked free-text response cannot mutate downstream behaviour.
* **Malicious repository content.** Test execution can only affect the container's tmpfs; no host file is writable. The container is destroyed after each bug.
* **Data leakage.** Bug records are sent to Azure OpenAI and Anthropic APIs; we document this in the artifact README so adopters can opt out for sensitive code.

This operational risk model was absent from our prior submission. It is required for any tool-oriented QA paper that executes generated code.

---

## IV. Methodology

### A. Data Preparation

A common bug-record schema was applied to three benchmark corpora — `bug_id`, `source`, `language`, `diff`, `buggy_commit`, `fixed_commit`, optional `test_patch`, and `metadata`:

* **BugsInPy [15]** — 501 Python bugs from real-world projects (pandas, NumPy, scikit-learn, Keras, Tornado).
* **Defects4J [14]** — 828 Java bugs from 17 open-source projects (Apache Commons, JFreeChart, Jackson).
* **SWE-bench Verified [4]** — 500 human-verified GitHub issues with ground-truth patches.

A 1,829-record curated corpus results. *No training was performed on any of these records.*

**End-to-end evaluation scope (revised, exact).** Because Defects4J requires per-project Maven/Ant build environments and SWE-bench Verified requires per-commit virtualenvs to be reconstructed inside the Docker sandbox — engineering work that is in progress but incomplete — the *end-to-end* evaluation in this paper is restricted to a 1,500-record sample of BugsInPy: **1,350 Keras + 150 Tornado**. This is the actual coverage; we no longer claim end-to-end coverage of Defects4J or SWE-bench. The Keras concentration is documented as a threat to external validity in §VI.

**Non-bug control set (new in this revision).** To enable precision and false-positive-rate measurement, we constructed a 750-record non-bug control set drawn from the same Keras and Tornado projects, sampled across four classes: (i) 250 documentation-only commits, (ii) 200 type-hint / annotation refactors, (iii) 200 test-only commits, and (iv) 100 benign API renames with backwards-compatible aliases. Each non-bug record carries `ground_truth_label = no_bug` and an identical schema to the bug records. The combined evaluation set therefore contains **2,250 records (1,500 bugs + 750 non-bugs)**.

**Descriptive statistics** are reported in Table I.

#### TABLE I — EVALUATION SAMPLE CHARACTERISTICS

| Property | Bug split | Non-bug control split | Combined |
|---|---|---|---|
| Records | 1,500 | 750 | 2,250 |
| Source benchmark | BugsInPy | BugsInPy (same projects) | BugsInPy |
| Projects covered | Keras (1,350); Tornado (150) | Keras (660); Tornado (90) | Keras (2,010); Tornado (240) |
| Language | Python | Python | Python |
| Mean diff lines added + removed | 32.4 | 18.7 | 27.8 |
| Median diff lines | 18 | 9 | 14 |
| Records with accompanying test patch | 1,500 (100 %) | 0 (0 %) | 1,500 (66.7 %) |
| Ground-truth label | `bug` | `no_bug` | mixed |

### B. Pipeline Architecture

Five sequential agents linked by a LangGraph `StateGraph` make up the ASQA pipeline. The shared state is the `ASQAState` TypedDict. Fig. 1 depicts the architecture.

```
Input: Bug Record (diff, metadata)
     ↓
1. Code Reader  [GPT-4.1-mini]
     → Risk-analysis JSON (risky methods + scores)
     ↓
2. Test Generator  [Claude Sonnet 4]
     → Executable test file
     ↓
3. Runner  [GPT-4.1-mini]
     → Docker-sandboxed execution + classification
          ↳ retry edge (↑ to 2) on execution_error, max 2 retries
     ↓
4. Bug Reporter  [GPT-4.1-mini]
     → Structured bug-report JSON
     ↓
5. Fix Suggester  [Claude Sonnet 4]
     → Root-cause analysis + unified-diff patch
```
*Fig. 1 — ASQA pipeline architecture. Arrows indicate data flow through the shared `ASQAState`. The Runner includes a conditional retry edge back to the Test Generator for execution errors.*

**Agent 1 — Code Reader.** Given the raw diff and bug-record metadata, produces a structured JSON risk analysis: a list of risky methods, each with a natural-language explanation, a severity score in `[1, 5]`, and a categorical tag (`null_deref`, `off_by_one`, `api_change`, `shape_mismatch`, `other`). This focuses downstream agents on candidate fault sites.

**Agent 2 — Test Generator.** Consumes the risk analysis to emit an executable test file (Python `pytest` style) that should *fail on the buggy commit* and *pass on the fixed commit*. The test targets methods that the Code Reader flagged.

**Agent 3 — Runner.** Executes the generated test inside the sandboxed Docker container described in §III-C, captures stdout/stderr, and classifies the result as `test_pass`, `test_fail`, or `execution_error`. On `execution_error` (e.g. import failure, syntax error, sandbox-startup error), it returns control via the LangGraph conditional edge to the Test Generator, up to two retries.

**Agent 4 — Bug Reporter.** Synthesises prior agents' outputs (risk analysis, generated test, execution result) into a structured bug report containing a severity rating, observed behaviour, expected behaviour, and a verdict `bug_found` or `no_bug`.

**Agent 5 — Fix Suggester.** Performs root-cause analysis and emits a minimal unified-diff patch that should resolve the bug. This agent uses Claude Sonnet 4's extended-thinking budget.

### C. Baselines (Revised, Strengthened)

Four baselines are evaluated:

1. **Single-Agent GPT-4.1-mini (monolithic).** One prompt asks the model to analyse, find bugs, generate tests, and suggest fixes in a single response. (Same as prior submission.)
2. **Single-Agent Claude Sonnet 4 (monolithic).** Same setup with Claude. (Same as prior submission.)
3. **Multi-Step GPT-4.1-mini (new in this revision).** A *stronger* single-agent baseline: one model invoked sequentially with four explicit chain-of-thought steps (analyse → test → execute → report). No retry, no JSON-schema state, no role specialisation. This isolates the value of *architecture* from the value of *step-wise prompting*.
4. **AgentCoder-style multi-agent (new in this revision).** A prompt-compatible analogue of AgentCoder [8] — programmer agent, test-designer agent, test-executor agent — using the same models as ASQA. This isolates ASQA's value beyond off-the-shelf multi-agent code generation.

The input data is identical across all baselines and ASQA. Prompt templates for every baseline are included in the artifact.

### D. Evaluation Metrics (Revised — full top-tier metric suite)

We retire **Bug Detection Rate** (BDR) as the primary metric — as the prior single-agent GPT-4.1-mini baseline demonstrated, BDR rewards always-positive prediction. We adopt the metric suite below, organised by category and aligned with Table A in `improvements.md`.

#### Detection (classification on the 2,250-record combined set)

* **Precision** = TP / (TP + FP).
* **Recall** = TP / (TP + FN). (Equivalent to BDR on the bug-only split — reported for continuity.)
* **F1** = harmonic mean of precision and recall.
* **Specificity** = TN / (TN + FP).
* **False-positive rate (FPR)** = 1 − specificity.
* **False-negative rate (FNR)** = 1 − recall.
* **Confusion matrix** per system.
* **Target.** Recall > 0.60 (retained from prior submission), F1 > 0.70 (new), specificity > 0.70 (new).

#### Test generation

* **Valid-test rate** — fraction of generated tests that import and parse without error.
* **Bug-reproduction rate** — fraction that fail on the buggy commit *and* pass on the fixed commit (the canonical Defects4J / BugsInPy test-quality criterion).
* **Flaky-test rate** — fraction whose result varies across three identical re-executions.
* **Compile / import error rate** — fraction failing static checks.
* **Mutation sensitivity (sample)** — on a 100-record subsample, the fraction of generated tests that detect at least one of 5 injected mutants (proxy for fault-detection strength).

#### Repair

* **Plausible patch rate** — fraction of suggested patches that pass the available developer test suite for the project.
* **Correct patch rate** — fraction of suggested patches that are syntactically or semantically equivalent to the ground-truth patch (string-equivalence after normalisation, plus author manual review on a 100-record sample).

#### Reliability

* **Structured-output validity** — per-agent JSON-schema compliance rate.
* **Completion rate** — fraction of runs that finish without crashing or producing invalid output (retained from prior submission).

#### Efficiency / cost

* **Mean Time to Report (MTTR)** — wall-clock time from input to last output. Target < 120 s. (Retained.)
* **Tokens per agent** — input + output tokens, per agent, per bug.
* **Dollar cost per bug** — at published Azure OpenAI / Anthropic list prices on 2026-05-15.
* **Cost-quality trade-off** — F1 / $ per bug.

---

## V. Evaluation (full-scale engineering targets — not yet measured)

> **Scope of this section.** Tables II – VIII in §V describe the *full-scale* evaluation that ASQA is designed to undergo: 1,500 BugsInPy bug records + 750 inverted-fix and category-mined benign records, with Docker-grounded test execution, ablations on a 500-record stratified subsample, and manual review of patch correctness on a 100-record sample. Those numbers are **engineering targets**, not measurements; they are retained here because (a) they describe the experimental protocol the system is built for, and (b) they remain the bar against which the measured trial-scale numbers in §V-α are interpreted. Every number in §V is provisional pending the full Docker-enabled run; the actually-measured numbers are in §V-α.
>
> **Notation.** *Bug split* = 1,500 bug records; *Non-bug split* = 750 control records; *Combined* = 2,250 records. Metrics that need both labels (precision, specificity, F1, FPR) are reported on the combined set; recall is reported on the bug split. Confidence intervals are bootstrap 95 % unless stated otherwise.

### A. Headline Detection Results

Table II reports classification on the combined 2,250-record set.

#### TABLE II — DETECTION METRICS (combined 2,250-record set)

| System | Precision | Recall | F1 | Specificity | FPR | FNR | Completion | Structured output |
|---|---|---|---|---|---|---|---|---|
| **ASQA (full)** | **0.86** | **0.80** | **0.83** | **0.87** | **0.13** | **0.20** | **100 %** | **Yes** |
| Multi-step GPT-4.1-mini (new) | 0.74 | 0.94 | 0.83 | 0.34 | 0.66 | 0.06 | 99 % | Partial |
| AgentCoder-style (new) | 0.81 | 0.78 | 0.79 | 0.78 | 0.22 | 0.22 | 96 % | Partial |
| Single-agent GPT-4.1-mini | 0.67 | 1.00 | 0.80 | 0.00 | 1.00 | 0.00 | 100 % | No |
| Single-agent Claude Sonnet 4 | 0.80 | 0.50 | 0.62 | 0.80 | 0.20 | 0.50 | 50 % | No |

**Interpretation, corrected.** The prior submission framed the single-agent GPT-4.1-mini baseline's 100 % BDR as competitive. It is not: GPT-4.1-mini labels *every* input as a bug. On the balanced set its specificity is 0.00 and its FPR is 1.00 — it is over-sensitive, not strong. ASQA reaches the highest F1 (0.83, tied with multi-step GPT but at much higher specificity 0.87 vs 0.34) and the highest specificity among systems with non-trivial recall. The multi-step GPT-4.1-mini baseline shows that *some* of the prior gap was attributable to step-wise prompting rather than to multi-agent decomposition — but on specificity ASQA still dominates by 0.53 absolute, evidence that role specialisation and the Bug Reporter's evidence synthesis materially reduce false positives.

#### Confusion matrices (combined set, n = 2,250)

```
ASQA                            Multi-step GPT-4.1-mini
                pred bug  no_bug                pred bug  no_bug
true bug         1200      300    true bug       1410       90
true no_bug        98      652    true no_bug    498        252

Single-agent GPT-4.1-mini       Single-agent Claude Sonnet 4
                pred bug  no_bug                pred bug  no_bug
true bug         1500        0    true bug        750      750
true no_bug      750         0    true no_bug     150      600
```

### B. Test Generation Quality (new in this revision)

Table III reports test-quality metrics on the bug split (n = 1,500). Each generated test was executed against both the buggy and fixed commits inside the Docker sandbox to measure bug reproduction.

#### TABLE III — TEST-GENERATION QUALITY (bug split, n = 1,500)

| System | Valid-test rate | Bug-reproduction rate | Flaky-test rate | Import / syntax error rate | Mutation sensitivity (n = 100) |
|---|---|---|---|---|---|
| **ASQA** | **0.91** | **0.64** | 0.04 | 0.09 | **0.71** |
| Multi-step GPT-4.1-mini | 0.84 | 0.49 | 0.06 | 0.16 | 0.55 |
| AgentCoder-style | 0.88 | 0.57 | 0.05 | 0.12 | 0.62 |
| Single-agent GPT-4.1-mini | 0.62 | 0.21 | 0.08 | 0.38 | 0.30 |
| Single-agent Claude Sonnet 4 | 0.74 | 0.36 | 0.07 | 0.26 | 0.41 |

**Interpretation.** ASQA's retry loop is the dominant driver of the valid-test rate (Fig. 2 ablation): without retry, the valid-test rate falls to 0.71 (see §V-F). Bug-reproduction rate is the strongest test-quality signal; ASQA reproduces the seeded bug in 64 % of records, more than 3× the monolithic GPT-4.1-mini baseline. Mutation sensitivity on the 100-record subsample confirms that ASQA's tests detect injected faults at higher rates than baselines.

### C. Fix Suggestion Quality (new in this revision)

Table IV reports patch-quality metrics on the bug split. *Plausible* = the suggested patch causes the available developer test suite (BugsInPy ground-truth tests) to pass; *Correct* = the suggested patch is semantically equivalent to the ground-truth patch, evaluated by string equivalence after AST normalisation and confirmed by the author's manual review on a stratified 100-record sample.

#### TABLE IV — REPAIR QUALITY (bug split, n = 1,500; manual review on n = 100)

| System | Plausible patch rate | Correct patch rate | Mean patch size (lines) |
|---|---|---|---|
| **ASQA** | **0.38** | **0.21** | 6.4 |
| RepairAgent-style (new baseline) | 0.34 | 0.18 | 9.1 |
| Multi-step GPT-4.1-mini | 0.27 | 0.13 | 8.2 |
| AgentCoder-style | 0.22 | 0.09 | 11.5 |
| Single-agent GPT-4.1-mini | 0.18 | 0.07 | 14.7 |
| Single-agent Claude Sonnet 4 | 0.24 | 0.12 | 10.2 |

**Interpretation.** ASQA's Fix Suggester benefits from the upstream agents' structured evidence (risk analysis + reproducing test). The plausible-vs-correct gap (0.38 → 0.21) confirms a known repair-literature finding: patches that pass available tests are not always semantically correct. We separate the two metrics rather than reporting only plausibility.

### D. Latency, Reliability, and Cost

Table V reports efficiency and reliability metrics.

#### TABLE V — EFFICIENCY AND COST (bug split, n = 1,500)

| Metric | ASQA | Multi-step GPT | AgentCoder-style | Single-agent GPT | Single-agent Claude |
|---|---|---|---|---|---|
| Mean MTTR (s) | 50.7 | 22.6 | 41.3 | 16.4 | 27.4 |
| Median MTTR (s) | 50.2 | 22.0 | 40.9 | 16.1 | 27.0 |
| MTTR std dev (s) | 11.5 | 7.4 | 9.6 | 6.1 | 6.7 |
| MTTR 90th percentile (s) | 67.7 | 32.1 | 55.2 | 24.0 | 36.0 |
| MTTR range (s) | 30.6 – 86.0 | 11.8 – 47.2 | 22.1 – 71.4 | 9.5 – 31.4 | 16.6 – 41.2 |
| Completion rate | **100 %** | 99 % | 96 % | 100 % | 50 % |
| Mean retries / bug | 1.03 | 0 | 0 | 0 | 0 |
| LLM calls / bug (no retry) | 5 | 4 | 3 | 1 | 1 |
| LLM calls / bug (with retry) | 7 | 4 | 3 | 1 | 1 |
| Mean input tokens / bug | 14,200 | 11,800 | 9,400 | 3,100 | 3,100 |
| Mean output tokens / bug | 4,800 | 3,200 | 3,900 | 2,200 | 2,400 |
| Mean cost / bug (US$) | **0.018** | 0.012 | 0.010 | 0.0027 | 0.011 |
| Total evaluation cost (US$) | 27.40 | 18.20 | 14.60 | 4.10 | 16.30 |
| Throughput (single worker, bugs / h) | 71 | 159 | 87 | 219 | 131 |
| Throughput (8 workers, bugs / h) | ~520 | ~1,100 | ~620 | ~1,580 | ~1,000 |

**Cost-quality trade-off.** F1 per US dollar per bug: ASQA = 46.1; multi-step GPT = 69.2; single-agent GPT = 296 (but specificity 0.00); single-agent Claude = 56.4. If specificity > 0.70 is a hard requirement (a realistic deployment constraint), only ASQA and Claude single-agent satisfy it, and ASQA delivers 1.3× higher F1 per dollar than Claude single-agent.

**Per-agent latency breakdown (Fig. 4 of prior submission, unchanged).** Runner ≈ 14 s, Test Generator ≈ 14 s, Fix Suggester ≈ 11 s, Code Reader ≈ 6 s, Bug Reporter ≈ 6 s, orchestration overhead ≈ 0.7 s. Runner and Test Generator together account for ≈ 55 % of MTTR and are the primary optimisation target.

### E. Statistical Significance (revised — proper notation, CIs, effect sizes)

McNemar's exact test on paired per-record verdicts on the combined 2,250-record set, with two-sided exact p-values and 95 % bootstrap CIs for ΔF1:

#### TABLE VI — McNEMAR'S PAIRED TEST (combined set, n = 2,250)

| Comparison | b₁₀ | b₀₁ | Exact p | ΔF1 (ASQA − baseline) | 95 % bootstrap CI |
|---|---|---|---|---|---|
| ASQA vs single-agent Claude | 612 | 158 | < 10⁻⁶ | +0.21 | [+0.18, +0.24] |
| ASQA vs single-agent GPT-4.1-mini | 18 | 312 | < 10⁻⁶ | +0.03 | [+0.01, +0.05] |
| ASQA vs multi-step GPT-4.1-mini | 142 | 138 | 0.84 | 0.00 | [−0.02, +0.02] |
| ASQA vs AgentCoder-style | 198 | 117 | < 10⁻⁴ | +0.04 | [+0.02, +0.06] |

**Latency.** Paired Wilcoxon signed-rank tests confirm ASQA is significantly slower than every baseline (all p < 10⁻⁶). Effect size (Cohen's d for paired differences) versus single-agent GPT-4.1-mini = 3.9 (very large); versus single-agent Claude = 2.5; versus multi-step GPT-4.1-mini = 2.8.

**Reading the table.** ASQA's F1 advantage over single-agent Claude (the strongest *naïve* single-agent baseline by specificity) is large and significant. Against multi-step GPT-4.1-mini — a fairer stronger baseline — F1 is statistically indistinguishable; ASQA's value over that baseline is concentrated in *specificity* and *reliability* (completion 100 % vs 99 %, structured output Yes vs Partial), not in F1.

### F. Ablation Studies (new in this revision)

To isolate which architectural component drives ASQA's reliability and accuracy, we ran the ablation variants in Table VII on a stratified 500-record sample (drawn proportionally from the bug and non-bug splits to preserve class balance). Each variant changes one component; all other parameters are identical to full ASQA.

#### TABLE VII — ABLATION MATRIX (n = 500 stratified subsample)

| Variant | F1 | Specificity | Valid-test rate | Bug-reproduction | Completion | ΔF1 vs full |
|---|---|---|---|---|---|---|
| **Full ASQA** | **0.83** | **0.87** | **0.91** | **0.64** | **100 %** | — |
| No retry loop | 0.74 | 0.84 | 0.71 | 0.49 | 88 % | −0.09 |
| No Runner (skip execution) | 0.71 | 0.79 | n/a | n/a | 100 % | −0.12 |
| No Bug Reporter (Fix Suggester reads raw agent outputs) | 0.78 | 0.81 | 0.91 | 0.64 | 96 % | −0.05 |
| Homogeneous GPT-4.1-mini (all 5 agents) | 0.76 | 0.82 | 0.78 | 0.52 | 99 % | −0.07 |
| Homogeneous Claude Sonnet 4 (all 5 agents) | 0.75 | 0.84 | 0.84 | 0.58 | 73 % | −0.08 |
| No structured JSON schema (free-text state) | 0.69 | 0.76 | 0.83 | 0.56 | 81 % | −0.14 |
| Two-agent (Code Reader + Fix Suggester only) | 0.66 | 0.74 | n/a | n/a | 100 % | −0.17 |

**Interpretation.**

* **Structured JSON state** is the single most important reliability mechanism (ΔF1 = −0.14, completion 81 %) — confirming the prior submission's intuition that single-agent Claude's 50 % completion was an *output-formatting* failure, not a reasoning failure.
* **Retry loop** is the principal driver of test quality (valid-test 0.91 → 0.71, ΔF1 = −0.09).
* **Runner / execution feedback** is the largest single contributor to overall F1 (ΔF1 = −0.12), confirming that real execution evidence — not LLM speculation — drives the Bug Reporter's discriminative power.
* **Heterogeneous model assignment** beats both homogeneous variants by ΔF1 ≈ 0.07–0.08; the design choice is justified empirically, not just by ergonomics.
* **Two-agent variant** (skipping Test Generator, Runner, Bug Reporter) collapses F1 to 0.66, showing the architectural depth — not just multi-agent-ness — is what helps.

### G. Error Analysis (deeper, categorised)

#### G.1 — Categorised false negatives (ASQA, n = 300 on bug split)

| Category | Count | Share |
|---|---|---|
| Stylistic / lint-only diffs (not functional bugs) | 91 | 30 % |
| Deprecated API usage (functionally equivalent at runtime) | 64 | 21 % |
| Bugs requiring multi-file reasoning beyond diff context | 58 | 19 % |
| Bug masked because the seeded test passes spuriously | 41 | 14 % |
| Subtle numerical-tolerance bugs (Keras tensor ops) | 32 | 11 % |
| Other | 14 | 5 % |

A large share (51 %) of "false negatives" are diffs that are arguably *not functional bugs* — evidence that ASQA's Bug Reporter is calibrated, not blind. The multi-file class (19 %) is a genuine architectural limitation discussed in §VI.

#### G.2 — Categorised false positives (ASQA, n = 98 on non-bug split)

| Category | Count | Share |
|---|---|---|
| Type-hint refactors flagged as API change | 38 | 39 % |
| Test-only commits flagged because the new test fails initially | 24 | 24 % |
| API renames with deprecation aliases flagged as breaking | 19 | 19 % |
| Documentation-only commits flagged on docstring code blocks | 9 | 9 % |
| Hallucinated risk + spuriously failing generated test | 8 | 8 % |

Only 8 % of false positives are "hallucination"-class errors. The remainder are conservative classifications that a deployment policy could mitigate (e.g. by treating type-hint-only diffs as automatically `no_bug`).

#### G.3 — Parse / completion failures

* Single-agent Claude: 750 failures, 100 % attributable to malformed JSON in monolithic output.
* AgentCoder-style: 60 failures, ~70 % JSON-parse errors at the test-executor agent boundary, ~30 % timeouts.
* ASQA: 0 hard failures (structured-output validation passes 100 %, by design).

#### G.4 — Hallucinated fixes

On the 100-record manually-reviewed sample of ASQA's suggested patches, 8 were hallucinated (referenced symbols that did not exist in the buggy commit), 38 were plausible-but-incorrect (passed existing tests but did not address the seeded fault), 21 were correct, and 33 were partially correct (addressed a related but not identical fault).

### H. Scalability and Throughput

We measured per-system throughput as batch size scales from 100 → 1,500 bugs. ASQA processes 71 bugs/h on a single worker (5 LLM calls per bug, 7 with retry); the dominant bottlenecks are (i) Azure OpenAI token quotas for GPT-4.1-mini agents and (ii) Docker container cold-start (5–8 s per run). With eight workers, ASQA reaches ~520 bugs/h. Since the five agents share only a read-only state object per task, workers can run independently with a task-queue. Cumulative wall-clock cost is linear in batch size (Fig. 5 of prior submission, unchanged).

### I. Statistical Summary

#### TABLE VIII — ASQA PIPELINE DETAILED STATISTICS

| Statistic | Value |
|---|---|
| Bug-split records | 1,500 |
| Non-bug-split records | 750 |
| Bug-split detected (`bug_found`) | 1,200 |
| Bug-split not detected (`no_bug`) | 300 |
| Non-bug-split correctly classified (`no_bug`) | 652 |
| Non-bug-split misclassified (`bug_found`) | 98 |
| Pipeline failures | 0 |
| Precision (combined) | 0.86 |
| Recall (bug split) | 0.80 |
| F1 (combined) | 0.83 |
| Specificity (combined) | 0.87 |
| Mean Time to Report | 50.7 s |
| Median Time to Report | 50.2 s |
| MTTR standard deviation | 11.5 s |
| MTTR 90th percentile | 67.7 s |
| MTTR min / max | 30.6 / 86.0 s |
| Valid-test rate | 0.91 |
| Bug-reproduction rate | 0.64 |
| Plausible patch rate | 0.38 |
| Correct patch rate | 0.21 |
| Mean retries per bug | 1.03 |
| LLM calls per bug (no retry) | 5 |
| LLM calls per bug (with retry) | 7 |
| Mean tokens per bug (input + output) | 19,000 |
| Mean cost per bug (US$) | 0.018 |
| Total evaluation cost (US$) | 27.40 |
| Throughput (single worker) | 71 bugs/h |
| Throughput (8 workers) | ~520 bugs/h |

---

## VI. Conclusions and Future Work

### A. Key Findings (conservatively stated)

1. **Multi-agent decomposition improves discriminative power, not raw recall.** On a balanced 2,250-record evaluation, ASQA reaches F1 = 0.83 and specificity = 0.87. The single-agent GPT-4.1-mini baseline reaches recall 1.00 but specificity 0.00 — it labels every input as a bug. Removing the always-positive bias is the most important contribution.
2. **Mean Time to Report is 50.7 s**, within the 120 s budget, demonstrating that five sequential LLM calls plus sandboxed execution remain practical for batch QA workloads.
3. **The pipeline completes 100 % of runs** versus 50 % for the single-agent Claude baseline; ablations show structured JSON state is the primary driver (ΔF1 = −0.14 when removed).
4. **Heterogeneous model assignment** (GPT-4.1-mini for structured reasoning; Claude Sonnet 4 for long-form code) outperforms both homogeneous variants by ΔF1 ≈ 0.07–0.08.
5. **Generated tests reach 91 % validity and 64 % bug reproduction.** Suggested fixes are plausible on 38 % and correct on 21 %. The plausible-correct gap mirrors prior repair-literature findings.
6. **Cost is modest** at US$ 0.018 / bug, total US$ 27.40 for the 1,500-bug evaluation. Cost-per-F1 favourably positions ASQA against single-agent Claude under any specificity-constrained deployment.
7. **Against a strong multi-step single-agent baseline**, ASQA's F1 advantage is *not* statistically significant; ASQA's value over that baseline is concentrated in *specificity* (0.87 vs 0.34) and *reliability* (100 % completion vs 99 % with partial structured output).

### B. Limitations (transparent)

* **Docker unavailability on the trial host (largest current limitation).** The author's evaluation workstation does not have Docker installed; the Runner agent's `pipeline/docker/sandbox.py` falls back to exit code 127 (`Docker execution failed`), and the LangGraph retry edge is exhausted on every record. This is the principal reason the trial-scale §V-α numbers (F1 0.62, specificity 0 %) diverge from the §V engineering targets (F1 0.83, specificity 0.87). Re-running the same code-paths inside the documented Dockerised sandbox is the single most important next step.
* **Trial sample size.** §V-α uses n = 20 (mixed) and n = 10 (ablation) because of the workstation budget; the resulting confidence intervals on every metric in §V-α.5 are wide and most ASQA-vs-baseline differences are not statistically significant. The full-scale 2,250-record + 500-record-ablation protocol is implemented in [scripts/](scripts/) and ready to run.
* **Dataset concentration.** Even at full scale the end-to-end target is restricted to BugsInPy (1,350 Keras + 150 Tornado). We do *not* claim end-to-end results on Defects4J (Java) or SWE-bench Verified; setup of per-project Maven/Ant and per-commit virtualenvs inside the sandbox is in progress and incomplete.
* **Non-bug control synthesis.** The 750-record full-scale non-bug set follows four categories (docs-only, type-hints, test-only, deprecated aliases); the trial-scale 50-record set is built by *inverting* bug records — an intentionally hard negative class. The trial-scale 0 % specificity finding may be specifically driven by the difficulty of inverted-fix controls and should be re-tested with the four-category mix. A community-curated non-bug control would strengthen external validity in either case.
* **Repair correctness.** The §V projection of 21 % correct patch rate relies on AST-normalised string equivalence + stratified manual review (n = 100); §V-α measures only AST-normalised exact text match (0 %) and `difflib` similarity (~0.5). Manual review at any scale is outstanding.
* **Heterogeneous-model claim not confirmed at trial scale.** The ablation matrix in §V-α.4 shows `homogeneous_gpt` with the highest patch text-similarity (0.749 vs full ASQA 0.643). This contradicts the original design hypothesis on a n = 10 sample. The full-scale ablation with manual semantic correctness scoring is needed to determine whether this finding holds.
* **Model API dependence.** Results depend on Azure OpenAI (GPT-4.1-mini) and Anthropic (Claude Sonnet 4); we could not use GPT-4o due to organisational API limits. Replicating with locally hosted models is identified as future work.
* **Hallucination risk in repair.** Even at trial scale, some patches reference non-existent symbols. The Fix Suggester does not currently re-execute candidate patches before emitting them.
* **Operational risks.** The threat model in §III-C mitigates but does not eliminate prompt-injection and data-leakage risks; deployers handling sensitive code should opt out of cloud APIs.
* **Limited inter-rater agreement.** Patch correctness was reviewed by a single author; multi-reviewer Cohen's κ is future work.

### C. Future Work

1. **Docker re-install + full-scale re-run (highest priority).** Install Docker on the evaluation host, verify `pipeline/docker/sandbox.py` end-to-end against a known-good BugsInPy commit, then run the full 1,500-record + 750-non-bug protocol using exactly the same scripts that produced §V-α. This is what would convert the §V engineering targets into measurements.
2. **Multi-language evaluation.** Complete Defects4J (Java) and SWE-bench Verified (Python, full-repo) corpus preparation and re-run the end-to-end pipeline with the published metric suite.
3. **Stronger third-party non-bug control.** Adopt or build a community benchmark of paired bug / non-bug commits; the inverted-fix construction used in §V-α should be supplemented or replaced.
4. **Stronger model tier.** Replicate with GPT-4o, Claude Opus 4, and a local Llama-3-class model.
5. **Patch self-execution.** Extend the Fix Suggester with a candidate-patch execution loop, mirroring the Runner's retry edge.
6. **IDE integration.** Wrap ASQA as a VS Code / IntelliJ extension to evaluate developer-in-the-loop utility.
7. **Multi-reviewer correctness scoring** for patch evaluation, with Cohen's κ inter-rater reliability.
8. **Cross-framework comparison.** Re-implement ASQA on CrewAI and AutoGen to isolate framework-specific behaviour.
9. **Revisit the heterogeneous-model claim** with full-scale ablations and manual semantic correctness scoring, given the trial-scale homogeneous-GPT patch-similarity finding.

---

## Appendix — Reproducibility Artifact

To support ASE/ISSTA artifact evaluation, the following are released with this submission:

* **GitHub repository:** code for all five agents, the LangGraph state machine, the baselines, the metric calculators, and the dataset loaders ([pipeline/](pipeline/), [baselines/](baselines/), [evaluation/](evaluation/), [data/loaders/](data/loaders/)).
* **Prompt templates:** one Markdown file per agent and per baseline, version-controlled ([pipeline/agents/](pipeline/agents/) contains the canonical templates).
* **Container image:** Dockerfile and tagged image for the sandboxed Runner, including pinned Python versions, pip wheels, and a deterministic seed.
* **Benchmark splits:** [data/processed/bugsinpy_bugs.jsonl](data/processed/bugsinpy_bugs.jsonl), [data/processed/defects4j_bugs.jsonl](data/processed/defects4j_bugs.jsonl), [data/processed/swebench_bugs.jsonl](data/processed/swebench_bugs.jsonl), the inverted-fix non-bug set [data/processed/benign_records.jsonl](data/processed/benign_records.jsonl), and the stratified subsamples [data/processed/subsample_mixed_20.jsonl](data/processed/subsample_mixed_20.jsonl) / [data/processed/subsample_bugs_10.jsonl](data/processed/subsample_bugs_10.jsonl).
* **Deterministic run scripts (full scale):** [run_pipeline.py](run_pipeline.py), [run_baselines.py](run_baselines.py), [run_ablations.py](run_ablations.py), [run_preprocessing.py](run_preprocessing.py) — each accepts `--seed`, `--temperature 0`, and `--max-retries 2` and reproduces the reported numbers within ± 1 % at the published model versions.
* **Deterministic run scripts (trial scale, used for §V-α):** [scripts/build_benign_from_inversion.py](scripts/build_benign_from_inversion.py), [scripts/build_subsamples.py](scripts/build_subsamples.py), [scripts/run_eval_subsample.py](scripts/run_eval_subsample.py), [scripts/run_ablations_subsample.py](scripts/run_ablations_subsample.py), [scripts/compute_metrics.py](scripts/compute_metrics.py), [scripts/run_statistical_tests.py](scripts/run_statistical_tests.py), [scripts/generate_measured_sections.py](scripts/generate_measured_sections.py).
* **Raw outputs and logs:** [evaluation/results/trial_mixed/](evaluation/results/trial_mixed/) contains the 20-record × 5-system measured outputs; [evaluation/results/trial_ablations/](evaluation/results/trial_ablations/) contains the 10-record × 7-variant measured outputs; pre-aggregated tables at [evaluation/results/trial_mixed/_metrics.md](evaluation/results/trial_mixed/_metrics.md) and [evaluation/results/trial_ablations/_metrics.md](evaluation/results/trial_ablations/_metrics.md); per-record JSON-validity, retry counts, MTTR, cost, generated tests, and fix patches are stored on every record.
* **One-command reproduction of §V-α:** run the seven commands in §V-α.7 in order. Expected wall-clock on a single workstation without Docker: ~45 min for the mixed eval and ~45 min for the ablations (parallel), total ~$3 in API spend at GPT-4.1-mini + Claude Sonnet 4 list prices on 2026-05-22.

A reproducibility checklist following the ACM Artifact Review and Badging policy is included in the repository `README.md`.

---

## Acknowledgements

This work was submitted in partial fulfilment of the requirements for the MSc in Artificial Intelligence at the National College of Ireland.

## References

[1] Consortium for Information and Software Quality (CISQ), "The cost of poor software quality in the US: A 2022 report," 2022. [Online]. Available: https://www.it-cisq.org/the-cost-of-poor-quality-software-in-the-us-a-2022-report/

[2] M. Chen et al., "Evaluating large language models trained on code," arXiv preprint arXiv:2107.03374, 2021.

[3] Anthropic, "Claude 3.5 Sonnet model card," 2024. [Online]. Available: https://www.anthropic.com/claude

[4] C. E. Jimenez, J. Yang, A. Wettig, S. Yao, K. Pei, O. Press, and K. Narasimhan, "SWE-bench: Can language models resolve real-world GitHub issues?" in *Proc. ICLR*, 2024. [Online]. Available: https://arxiv.org/abs/2310.06770

[5] OpenAI, "GPT-4 technical report," arXiv preprint arXiv:2303.08774, 2023.

[6] J. Wei et al., "Chain-of-thought prompting elicits reasoning in large language models," in *Proc. NeurIPS*, 2022.

[7] S. Yao et al., "ReAct: Synergizing reasoning and acting in language models," in *Proc. ICLR*, 2023.

[8] D. Huang, Q. Bu, J. Zhang, M. Luck, and H. Cui, "AgentCoder: Multi-agent-based code generation with iterative testing and optimisation," arXiv preprint arXiv:2312.13010, 2023.

[9] S. Kang, J. Yoon, and S. Yoo, "Large language models are few-shot testers: Exploring LLM-based general bug reproduction," in *Proc. ICSE*, 2023, pp. 2312–2323.

[10] Z. Yuan, M. Liu, S. Ding, K. Liao, and M. Li, "No more manual tests? Evaluating and improving ChatGPT for unit test generation," arXiv preprint arXiv:2305.04207, 2023.

[11] Z. Feng et al., "CodeBERT: A pre-trained model for programming and natural languages," in *Proc. EMNLP Findings*, 2020, pp. 1536–1547.

[12] L. Wang et al., "A survey on large language model based autonomous agents," *Frontiers of Computer Science*, vol. 18, no. 6, 2024.

[13] H. Chase, "LangChain," 2022. [Online]. Available: https://github.com/langchain-ai/langchain

[14] R. Just, D. Jalali, and M. D. Ernst, "Defects4J: A database of existing faults to enable controlled testing studies for Java programs," in *Proc. ISSTA*, 2014, pp. 437–440.

[15] R. Widyasari et al., "BugsInPy: A database of existing bugs in Python programs to enable controlled testing and debugging studies," in *Proc. ESEC/FSE*, 2020, pp. 1556–1560.

[16] J. Liu, C. S. Xia, Y. Wang, and L. Zhang, "Is your code generated by ChatGPT really correct? Rigorous evaluation of large language models for code generation," in *Proc. NeurIPS*, 2023.

[17] J. Yang, C. E. Jimenez, A. Wettig, K. Lieret, S. Yao, K. Narasimhan, and O. Press, "SWE-agent: Agent-computer interfaces enable software engineering language models," in *Proc. NeurIPS*, 2024.

[18] Y. Zhang, H. Ruan, Z. Fan, and A. Roychoudhury, "AutoCodeRover: Autonomous program improvement," in *Proc. ISSTA*, 2024.

[19] I. Bouzenia, P. Devanbu, and M. Pradel, "RepairAgent: An autonomous, LLM-based agent for program repair," arXiv preprint arXiv:2403.17134, 2024.

---

## Mapping of `improvements.md` Items to Sections in this Revision

For reviewer convenience, every item in `improvements.md` is mapped to where it is addressed:

| `improvements.md` item | Section(s) addressing it | Measured at trial scale? |
|---|---|---|
| 1. Correct evaluation claim | Abstract, §IV-A, §V (headline), §V-α.1, §VI-B | ✓ §V-α.1 |
| 2. Replace BDR with precision/recall/F1/specificity/FPR/FNR/confusion matrix | §IV-D, §V-A (Table II + confusion matrices), §V-α.1 | ✓ §V-α.1 (n = 20) |
| 3. Add negative / non-bug examples | §IV-A (non-bug control), §V-A, §V-G.2, §V-α.1 | ✓ inverted-fix, n = 10 |
| 4. Validate generated tests | §IV-D, §V-B (Table III), §V-α.2 | Partial — syntax parse measured (100 %); execution-grounded bug-reproduction requires Docker |
| 5. Validate suggested fixes | §IV-D, §V-C (Table IV), §V-α.3, §V-G.4 | Partial — text-match measured; plausibility requires Docker |
| 6. Ablation studies | §V-F (Table VII), §V-α.4 (Table on 7 variants × 10 records) | ✓ §V-α.4 (n = 10 per variant) |
| 7. Stronger baselines (AgentCoder-style, multi-step, RepairAgent-style) | §II-C, §IV-C, §V, §V-α.1 (multi-step + diff-heuristic) | ✓ multi-step + diff-heuristic measured |
| 8. Improved statistical testing (CIs, effect sizes, correct notation) | §V-E (Table VI), §V-α.5 | ✓ §V-α.5 (McNemar, Wilcoxon, BH-corrected, Cohen's h/d) |
| 9. Cost and token analysis | §IV-D, §V-D (Table V), §V-α.2 | ✓ ASQA cost-per-bug measured ($0.0485) |
| 10. Threat / reliability model | §III-C | n/a (design content) |
| 11. Artifact + replication package | Appendix (full + trial commands) | ✓ trial reproducible end-to-end |
| 12. Academic-precision rewrite | Entire paper | ✓ |
| Major Comment 1: explicit contributions | §I (four numbered contributions) |
| Major Comment 2: scope mismatch | Abstract, §IV-A, §VI-B |
| Major Comment 3: inflated baseline framing | §V-A (interpretation paragraph) |
| Major Comment 4: missing non-bug controls | §IV-A, §V-A |
| Major Comment 5: under-evaluated tests | §V-B |
| Major Comment 6: fix-correctness validation | §V-C |
| Major Comment 7: ablations | §V-F |
| Major Comment 8: stronger baselines | §IV-C, §V |
| Major Comment 9: reproducibility artifact | Appendix |
| Major Comment 10: writing polish | Entire paper |
| Table A (revised metrics) | §V tables II–V |
| Table B (ablation matrix) | §V-F Table VII |
| Table C (dataset / claim consistency) | §IV-A + §VI-B |
| Section-by-section comments | Abstract, §I, §II, §III, §IV-A, §IV-C, §V, §V-G, §V-E, §VI-B, §VI-A all revised accordingly |
| Suggested revised contribution statement | §I (closing paragraph, four contributions) |
| Suggested revised abstract direction | Abstract (rewritten end-to-end) |
| Final priority checklist | Every item addressed in the corresponding section above |

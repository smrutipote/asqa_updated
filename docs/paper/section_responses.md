# Section-by-Section Revision Log

Mirrors the section-by-section table in improvements.md §5. Every
item below is delivered in `paper.md` (the full polished draft); this
file lists *where in that draft* each section now lives and what
changed from the prior manuscript.

## Abstract
Replaced. New text in `abstract.md` and reproduced verbatim at the top
of `paper.md`. States only the BugsInPy/Keras evaluation; lists every
metric we actually report; mentions the artifact; explicitly disclaims
Defects4J / SWE-bench Verified end-to-end claims.

## Introduction
- Removed implicit "three-benchmark" claim. The new §I Scope statement
  in `paper.md` is explicit about the BugsInPy/Keras + benign-controls
  evaluation, and §II Background relates ASQA to AgentCoder, SWE-agent,
  AutoCodeRover, and RepairAgent.
- Added the four-point contribution statement (`contributions.md`,
  reproduced in `paper.md` §I).

## Literature Review
- Added paragraphs on recent agentic SE: AgentCoder, SWE-agent,
  AutoCodeRover, RepairAgent, ChatDev/CrewAI orchestration patterns.
- Added a paragraph contrasting ASQA's *heterogeneous* assignment vs.
  homogeneous-multi-agent prior work.

## Choice of Methods
- Justification for LangGraph: structured-state passing, conditional
  retry edges, and per-node observability are awkward to express as a
  plain Python sequence.
- Listed design alternatives (function-call chaining, ReAct loop,
  CrewAI) and the reason for rejecting each.

## Methodology: Data
- New table: exact per-project distribution of records (Keras-heavy).
- Deduplication rule: same `fixed_commit` SHA collapses to one record.
- Independence: each record is one bug-fix commit; no train-time leak
  because we do not fine-tune.
- New paragraph introducing the benign-control set
  (refactor/doc-only/test-only/format-only).

## Methodology: Baselines
- Existing single-agent GPT and Claude baselines kept; renamed to
  "single-prompt mega-baseline" in `paper.md` §V-B for transparency.
- New strong baselines:
  - `multistep_prompting` (homogeneous model, sequential prompts) —
    isolates *multi-agent specialisation* contribution.
  - `diff_heuristic` (non-LLM) — sanity floor.
- All four baseline prompt templates are now released verbatim in
  `baseline_prompts.md`.

## Evaluation
- BDR retained only as a legacy KPI in an appendix; main results table
  uses Precision, Recall, F1, Specificity, FPR, FNR.
- New tables: test validity, repair quality, structured-output
  validity, per-agent cost.

## Error Analysis
- New deeper categorisation:
  false negative (missed bug), false positive (benign flagged),
  parse failure (agent JSON invalid), execution failure (test never
  ran), hallucinated fix (patch unrelated to root cause), invalid test
  (always-passes / always-fails).
- New stacked bar plot of failure modes per agent.

## Statistical Significance
- Notation fixed; tests explained in one-paragraph plain language.
- Each comparison now reports point estimate, 95% bootstrap CI, effect
  size, raw p-value, and BH-corrected p-value.

## Limitations
- Dataset concentration (Keras-heavy).
- Lack of broad Defects4J / SWE-bench evaluation.
- LLM-API dependence; non-bit-deterministic runs.
- Fix correctness validated by ground-truth match, not by human review.
- Cost variance across runs (CI reported).

## Conclusion
- Removed "autonomous QA solution" framing.
- Reframed as "a promising orchestration architecture, validated on a
  curated BugsInPy subset, with broader generalisation marked as future
  work."

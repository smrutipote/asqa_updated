# Responses to the Reviewer-Style Major Comments (§3 of improvements.md)

## MC1 — Contribution clarity
Replaced the end-of-introduction with an explicit four-point contribution
statement (`contributions.md`).

## MC2 — Evaluation scope mismatch
Abstract, methodology, evaluation, and conclusion are rewritten to claim
only the BugsInPy/Keras evaluation. Defects4J and SWE-bench Verified are
now described as corpus-preparation work; their loaders ship in the
artifact for follow-up.

## MC3 — Inflated baseline interpretation
The GPT-4.1-mini single-prompt baseline is now framed as
"high-recall / low-specificity / over-sensitive". BDR alone is moved to
an appendix and tagged "legacy". Main detection table reports
Precision, Recall, F1, Specificity, FPR, FNR.

## MC4 — Missing non-bug control set
Added benign-control records — refactor, doc-only, test-only,
format-only — mined from the same repositories.
See `data/loaders/benign_loader.py`. Records carry `gt_is_bug=False`.

## MC5 — Test generation under-evaluated
New metrics for generated tests: compile / parse rate, execution rate,
bug-reproduction rate (test fails on buggy revision), fix-pass rate
(test passes on fixed revision), and flaky rate (variance across N
repeats).  Implemented in `evaluation/test_validator.py` and consumed
by `kpi_calculator.py`.

## MC6 — Fix Suggester needs correctness evaluation
New `evaluation/patch_validator.py` distinguishes:
- *plausible* patches — apply cleanly + pass tests, and
- *correct* patches — semantically match the ground-truth diff after
  normalisation (header/whitespace/blank-line stripped).

Both are reported separately.

## MC7 — Need ablations to prove architecture
Eight ablation variants are now first-class in `pipeline/ablations.py`,
runnable via `python run_ablations.py`:
full, no_retry, no_runner, no_bug_reporter, homogeneous_gpt,
homogeneous_claude, no_structured_schema, plus the multistep-prompting
baseline as a fairer comparator.

## MC8 — Need stronger baselines
`baselines/multistep_prompting.py` is an AgentCoder-style sequential
homogeneous-model baseline that shares prompt context across stages
*without* role specialisation or model heterogeneity. `diff_heuristic.py`
is a non-LLM floor that demonstrates the BDR-can-be-gamed argument.

## MC9 — Reproducibility and artifact
- README rewritten as the artifact entry point.
- `.env.example` shipped.
- `scripts/reproduce.sh` is the one-command reproduction path.
- `docs/THREAT_MODEL.md` defines the operational threat surface.
- `evaluation/cost_tracker.py` records per-agent token, latency, and
  USD numbers into every result record.

## MC10 — Writing must be substantially polished
Section-by-section rewrite plan in `section_responses.md`. The new
abstract and contributions text in this folder are the first deliveries.

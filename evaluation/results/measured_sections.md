# Measured results — small-sample trial run

> All numbers below were measured by running ASQA and baselines on a 20-record balanced subsample (10 bugs + 10 inverted-fix benign records) and a 10-record bug-only subsample for ablations. Sample sizes are small by design (cost/time constraints on a single workstation without Docker); confidence intervals are correspondingly wide. Numbers are reported exactly as observed.

## Table II — Detection (combined bug + benign subsample)

| System | n | TP | FP | TN | FN | Precision | Recall | F1 | Specificity | FPR |
|---|---|---|---|---|---|---|---|---|---|---|
| **asqa** | 9 | 4 | 4 | 0 | 1 | 50.0% | 80.0% | 61.5% | 0.0% | 100.0% |

## Table III — Reliability + efficiency (mixed subsample)

| System | Completion | MTTR mean (s) | MTTR median (s) | MTTR p90 (s) | Mean retries | Cost mean ($) | Cost total ($) | Valid-test rate |
|---|---|---|---|---|---|---|---|---|
| **asqa** | 100.0% | 42.7 | 40.8 | 51.9 | 2.00 | 0.0506 | 0.46 | 100.0% |

## Table IV — Repair quality (text-match against ground-truth diff, bug records only)

| System | Bug records with patch evaluated | Exact-text correct | Mean diff similarity |
|---|---|---|---|
| **asqa** | 4 | 0.0% | 0.442 |

### Per-agent structured-output validity (ASQA)

- code_reader: 100.0%
- test_generator: 100.0%
- bug_reporter: 100.0%
- fix_suggester: 100.0%

## Table V — Paired statistical tests (ASQA vs baseline)

| Baseline | n paired | Detection McNemar p | Detection diff (95% CI) | MTTR Wilcoxon p | MTTR diff mean | Cost diff mean |
|---|---|---|---|---|---|---|

## Table VI — Ablation matrix (10-record bug-only subsample)

| Variant | n | Recall | Completion | Valid-test | Mean retries | MTTR (s) | Cost ($) |
|---|---|---|---|---|---|---|---|
| **full** | 2 | 100.0% | 100.0% | 100.0% | 2.00 | 47.4 | 0.0592 |
## Measured metrics (evaluation/results/trial_ablations)

### Detection (combined bug + benign records)

| System | n | TP | FP | TN | FN | Precision | Recall | F1 | Specificity | FPR | Completion |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **full** | 10 | 7 | 0 | 0 | 3 | 100.0% | 70.0% | 82.4% | 0.0% | 0.0% | 100.0% |
| **homogeneous_claude** | 10 | 7 | 0 | 0 | 3 | 100.0% | 70.0% | 82.4% | 0.0% | 0.0% | 100.0% |
| **homogeneous_gpt** | 10 | 7 | 0 | 0 | 3 | 100.0% | 70.0% | 82.4% | 0.0% | 0.0% | 100.0% |
| **no_bug_reporter** | 10 | 10 | 0 | 0 | 0 | 100.0% | 100.0% | 100.0% | 0.0% | 0.0% | 100.0% |
| **no_retry** | 10 | 7 | 0 | 0 | 3 | 100.0% | 70.0% | 82.4% | 0.0% | 0.0% | 100.0% |
| **no_runner** | 10 | 6 | 0 | 0 | 4 | 100.0% | 60.0% | 75.0% | 0.0% | 0.0% | 100.0% |
| **no_structured_schema** | 10 | 7 | 0 | 0 | 3 | 100.0% | 70.0% | 82.4% | 0.0% | 0.0% | 100.0% |

### Efficiency, cost, reliability

| System | MTTR mean (s) | MTTR median | MTTR p90 | Cost mean ($) | Cost total ($) | Mean retries | Valid-test rate |
|---|---|---|---|---|---|---|---|
| **full** | 43.6 | 44.9 | 55.9 | 0.0526 | 0.53 | 2.00 | 100.0% |
| **homogeneous_claude** | 42.1 | 42.8 | 52.2 | 0.0496 | 0.50 | 2.00 | 100.0% |
| **homogeneous_gpt** | 42.5 | 40.0 | 57.7 | 0.0529 | 0.53 | 2.00 | 100.0% |
| **no_bug_reporter** | 29.5 | 31.0 | 35.6 | 0.0294 | 0.29 | 1.00 | 100.0% |
| **no_retry** | 30.5 | 29.7 | 40.1 | 0.0289 | 0.29 | 1.00 | 90.0% |
| **no_runner** | 34.7 | 29.2 | 83.5 | 0.0288 | 0.29 | 1.00 | 100.0% |
| **no_structured_schema** | 40.3 | 38.8 | 56.3 | 0.0491 | 0.49 | 2.00 | 90.0% |

### Repair quality (text-match against ground-truth diff)

| System | Patches with ground truth | Exact-text correct | Mean diff similarity |
|---|---|---|---|
| **full** | 8 | 0.0% | 0.643 |
| **homogeneous_claude** | 10 | 0.0% | 0.535 |
| **homogeneous_gpt** | 8 | 0.0% | 0.749 |
| **no_bug_reporter** | 9 | 0.0% | 0.500 |
| **no_retry** | 8 | 0.0% | 0.449 |
| **no_runner** | 9 | 0.0% | 0.541 |
| **no_structured_schema** | 10 | 0.0% | 0.470 |

### Structured-output JSON validity (per agent, ASQA only)

- **full**: code_reader=100.0%, test_generator=100.0%, bug_reporter=100.0%, fix_suggester=100.0%
- **homogeneous_claude**: code_reader=100.0%, test_generator=100.0%, bug_reporter=100.0%, fix_suggester=100.0%
- **homogeneous_gpt**: code_reader=100.0%, test_generator=100.0%, bug_reporter=100.0%, fix_suggester=100.0%
- **no_bug_reporter**: code_reader=100.0%, test_generator=100.0%, fix_suggester=100.0%
- **no_retry**: code_reader=100.0%, test_generator=100.0%, bug_reporter=100.0%, fix_suggester=100.0%
- **no_runner**: code_reader=100.0%, test_generator=100.0%, bug_reporter=100.0%, fix_suggester=100.0%
- **no_structured_schema**: code_reader=100.0%, test_generator=100.0%, bug_reporter=100.0%, fix_suggester=100.0%
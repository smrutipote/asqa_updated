## Measured metrics (evaluation/results/trial_mixed)

### Detection (combined bug + benign records)

| System | n | TP | FP | TN | FN | Precision | Recall | F1 | Specificity | FPR | Completion |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **asqa** | 20 | 9 | 10 | 0 | 1 | 47.4% | 90.0% | 62.1% | 0.0% | 100.0% | 100.0% |
| **claude** | 20 | 6 | 7 | 0 | 1 | 46.2% | 85.7% | 60.0% | 0.0% | 100.0% | 70.0% |
| **diff_heuristic** | 20 | 8 | 7 | 3 | 2 | 53.3% | 80.0% | 64.0% | 30.0% | 70.0% | 100.0% |
| **gpt4o** | 20 | 10 | 10 | 0 | 0 | 50.0% | 100.0% | 66.7% | 0.0% | 100.0% | 100.0% |
| **multistep** | 20 | 3 | 8 | 2 | 7 | 27.3% | 30.0% | 28.6% | 20.0% | 80.0% | 100.0% |

### Efficiency, cost, reliability

| System | MTTR mean (s) | MTTR median | MTTR p90 | Cost mean ($) | Cost total ($) | Mean retries | Valid-test rate |
|---|---|---|---|---|---|---|---|
| **asqa** | 41.5 | 39.9 | 53.3 | 0.0485 | 0.97 | 2.00 | 100.0% |
| **claude** | 23.3 | 22.3 | 29.3 | 0.0000 | 0.00 | 0.00 | 70.0% |
| **diff_heuristic** | 0.0 | 0.0 | 0.0 | 0.0000 | 0.00 | 0.00 | 0.0% |
| **gpt4o** | 20.8 | 14.4 | 42.6 | 0.0000 | 0.00 | 0.00 | 100.0% |
| **multistep** | 32.3 | 30.9 | 48.4 | 0.0000 | 0.00 | 1.00 | 100.0% |

### Repair quality (text-match against ground-truth diff)

| System | Patches with ground truth | Exact-text correct | Mean diff similarity |
|---|---|---|---|
| **asqa** | 9 | 0.0% | 0.507 |
| **claude** | 7 | 14.3% | 0.609 |
| **diff_heuristic** | 0 | — | — |
| **gpt4o** | 10 | 20.0% | 0.586 |
| **multistep** | 7 | 28.6% | 0.641 |

### Structured-output JSON validity (per agent, ASQA only)

- **asqa**: code_reader=100.0%, test_generator=100.0%, bug_reporter=100.0%, fix_suggester=100.0%
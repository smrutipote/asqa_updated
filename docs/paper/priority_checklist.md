# Final Priority Checklist (§9 of improvements.md)

| # | Item                                                                       | Status     | Where implemented |
| - | -------------------------------------------------------------------------- | ---------- | ----------------- |
| 1 | Fix the evaluation-scope mismatch                                          | ✓ in paper | `abstract.md`, `section_responses.md` |
| 2 | Add non-bug examples; report precision/recall/F1, not only BDR             | ✓          | `data/loaders/benign_loader.py`, `evaluation/kpi_calculator.py` |
| 3 | Evaluate generated tests directly (validity, execution, repro, flakiness)  | ✓          | `evaluation/test_validator.py` + KPI helpers |
| 4 | Evaluate suggested fixes (plausible vs correct patches)                    | ✓          | `evaluation/patch_validator.py` |
| 5 | Add ablations proving multi-agent decomposition and retry loops matter     | ✓          | `pipeline/ablations.py`, `run_ablations.py` |
| 6 | Add stronger baselines from agentic SE / repair literature                 | ✓          | `baselines/multistep_prompting.py`, `baselines/diff_heuristic.py` |
| 7 | Report token/cost/latency breakdown and scaling behaviour                  | ✓          | `evaluation/cost_tracker.py`, `kpi_calculator.per_agent_token_breakdown` |
| 8 | Release an artifact (code, prompts, containers, splits, raw outputs, logs) | ✓          | `README.md`, `scripts/reproduce.sh`, `.env.example`, `pipeline/docker/` |
| 9 | Rewrite the full paper in polished academic English                        | ✓          | `paper.md` (full draft), `abstract.md`, `contributions.md`, `section_responses.md`, `baseline_prompts.md` |
| 10 | Make all claims conservative and exactly aligned with results             | ✓          | `paper.md` §I (Scope statement), §V-A (Datasets and labels), §VI (Limitations), `tables.md` Table C, `architecture.md` (stale three-benchmark claim removed) |

# Tables to Add into the Paper

Verbatim from improvements.md §4, with this artifact's implementation
status noted in the right-most column.

## Table A — Revised Evaluation Metrics

| Metric category | Metric                              | Why reviewers expect it                                                | Implementation |
| --------------- | ----------------------------------- | ---------------------------------------------------------------------- | -------------- |
| Detection       | Precision, Recall, F1, Specificity  | Prevents always-positive systems from appearing strong.                | `evaluation/kpi_calculator.py` (`precision`, `recall`, `f1`, `specificity`) |
| Detection       | False-positive and false-negative rates | Shows practical risk of noisy QA automation.                       | `kpi_calculator.fpr`, `fnr` |
| Test generation | Valid test rate                     | Measures whether generated tests compile/import and execute.            | `kpi_calculator.valid_test_rate` |
| Test generation | Bug reproduction rate               | Measures whether generated tests expose the real bug.                   | `kpi_calculator.bug_reproduction_rate` |
| Repair          | Plausible patch rate                | Patch passes available tests.                                           | `kpi_calculator.plausible_patch_rate` + `evaluation/patch_validator.py` |
| Repair          | Correct patch rate                  | Patch matches or is semantically equivalent to ground truth.            | `kpi_calculator.correct_patch_rate` + `patch_validator.patch_textually_matches` |
| Reliability     | Structured-output validity          | Measures JSON/schema compliance per agent.                              | `kpi_calculator.structured_output_validity` |
| Efficiency      | Latency, token cost, dollar cost, retries | Shows deployment feasibility.                                     | `kpi_calculator.calculate_mttr`, `calculate_avg_cost`, `avg_retries`, `per_agent_token_breakdown` |

## Table B — Required Ablation Matrix

| Variant                       | Purpose                                                | Expected reviewer value                          | Implementation |
| ----------------------------- | ------------------------------------------------------ | ------------------------------------------------ | -------------- |
| Full ASQA                     | Reference system                                       | Main result.                                     | `pipeline/ablations.py:full` |
| No retry loop                 | Tests value of Runner → Test Generator recovery        | Shows whether reliability comes from retry.      | `ablations.py:no_retry` |
| No Runner                     | Removes execution feedback                             | Shows importance of real execution.              | `ablations.py:no_runner` |
| No Bug Reporter               | Direct Fix Suggester from earlier agents               | Tests whether evidence synthesis matters.        | `ablations.py:no_bug_reporter` |
| Homogeneous GPT-4.1-mini      | All agents use GPT                                     | Tests heterogeneous assignment.                  | `ablations.py:homogeneous_gpt` |
| Homogeneous Claude            | All agents use Claude                                  | Tests model specialisation.                      | `ablations.py:homogeneous_claude` |
| Single-agent multi-step prompt | Stronger baseline than simple single prompt            | Fairer baseline.                                 | `baselines/multistep_prompting.py` |
| ASQA with weaker / no structured schema | Tests structured-output discipline           | Explains completion-rate gains.                  | `ablations.py:no_structured_schema` |

## Table C — Dataset and Claim Consistency

| Dataset             | Currently mentioned | Actually evaluated end-to-end? | Fix applied |
| ------------------- | ------------------- | ------------------------------ | ----------- |
| BugsInPy            | Yes                 | Yes — concentrated in Keras    | Paper now reports exact project distribution; avoids "broad Python coverage" claim. |
| Defects4J           | Yes                 | No / not end-to-end            | Moved to "future work / corpus preparation"; loader retained for follow-up. |
| SWE-bench Verified  | Yes                 | No / not end-to-end            | Removed from results claims; loader retained. |
| Benign / non-bug commits | No             | No                             | New benign-control set added (`data/loaders/benign_loader.py`). |

#!/usr/bin/env bash
# End-to-end reproduction script for ASQA.
#
# Re-runs every experiment described in the paper:
#   1. Build sandbox image
#   2. Run the full ASQA pipeline
#   3. Run all baselines
#   4. Run all ablations
#   5. Annotate test validity and patch correctness
#   6. Compute the metric suite
#   7. Run paired statistical tests
#
# Honours these env vars (override on the command line):
#   MAX_BUGS         – cap records processed (default: all)
#   RESULTS_PATH     – output directory (default: ./evaluation/results)
#   ASQA_SEED        – RNG seed (default: 42)

set -euo pipefail

MAX_BUGS="${MAX_BUGS:-}"
RESULTS_PATH="${RESULTS_PATH:-./evaluation/results}"
PROCESSED_DATA_PATH="${PROCESSED_DATA_PATH:-./data/processed}"
BENIGN_REPO="${BENIGN_REPO:-}"   # path:name:language; leave empty to skip mining
export ASQA_SEED="${ASQA_SEED:-42}"

mkdir -p "$RESULTS_PATH"

echo "==> Step 1/9  Build sandbox image"
docker build -f pipeline/docker/Dockerfile.sandbox \
    -t asqa-sandbox:latest pipeline/docker

echo "==> Step 2/9  Stamp gt_is_bug + mine benign controls"
if [[ -n "$BENIGN_REPO" ]]; then
    python run_preprocessing.py \
        --no-bugsinpy --no-defects4j --no-swebench \
        --benign-repo "$BENIGN_REPO" || true
else
    # Just stamp labels on existing bug JSONLs without re-running loaders.
    python -c "from run_preprocessing import stamp_bug_labels; stamp_bug_labels('$PROCESSED_DATA_PATH')"
fi

echo "==> Step 3/9  Full ASQA pipeline"
python run_pipeline.py ${MAX_BUGS}

echo "==> Step 4/9  Baselines (single-agent GPT/Claude + multistep + diff_heuristic)"
python run_baselines.py gpt4o ${MAX_BUGS} || true
python run_baselines.py claude ${MAX_BUGS} || true
python run_baselines.py multistep ${MAX_BUGS} || true
python run_baselines.py diff_heuristic ${MAX_BUGS} || true

echo "==> Step 5/9  Ablations"
python run_ablations.py ${MAX_BUGS} || true

echo "==> Step 6a/9 Annotate test validity (pipeline + baselines)"
for f in "$RESULTS_PATH/pipeline_outputs.jsonl" \
         "$RESULTS_PATH/baseline_multistep_outputs.jsonl" \
         "$RESULTS_PATH/baseline_gpt4o_outputs.jsonl" \
         "$RESULTS_PATH/baseline_claude_outputs.jsonl"; do
    [[ -f "$f" ]] && python -m evaluation.test_validator "$f" || true
done

echo "==> Step 6b/9 Annotate patch correctness (pipeline + baselines)"
for f in "$RESULTS_PATH/pipeline_outputs.jsonl" \
         "$RESULTS_PATH/baseline_multistep_outputs.jsonl" \
         "$RESULTS_PATH/baseline_gpt4o_outputs.jsonl" \
         "$RESULTS_PATH/baseline_claude_outputs.jsonl"; do
    [[ -f "$f" ]] && python -m evaluation.patch_validator "$f" || true
done

echo "==> Step 7/9  KPI suite"
python -m evaluation.kpi_calculator

echo "==> Step 8/9  Statistical tests"
for b in gpt4o claude multistep diff_heuristic; do
    bp="$RESULTS_PATH/baseline_${b}_outputs.jsonl"
    if [[ -f "$bp" ]]; then
        python -m evaluation.statistical_tests \
            "$RESULTS_PATH/pipeline_outputs.jsonl" \
            "$bp" \
            --out "$RESULTS_PATH/stat_tests_asqa_vs_${b}.json" || true
    fi
done

echo "==> Step 9/9  Done. Results in $RESULTS_PATH"

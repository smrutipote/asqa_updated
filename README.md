# ASQA — Autonomous Software QA Agent

A five-agent LLM pipeline that decomposes software quality assurance into
*code-risk analysis, test generation, sandboxed execution, bug reporting,*
and *fix suggestion*. Orchestrated with LangGraph; agents use a mix of
GPT-4.1-mini (Azure OpenAI) and Claude Sonnet 4 (Anthropic).

This README is the reproducibility entry point for the artifact described
in the paper.

## 1. Quick start

```bash
git clone <repo-url> asqa && cd asqa
cp .env.example .env                # then fill in API keys
pip install -r requirements.txt
docker pull python:3.11-slim        # used by the sandbox
python run_pipeline.py 5            # 5-bug smoke test
```

The smoke test should finish in ~3 minutes and write five records to
`evaluation/results/pipeline_outputs.jsonl`.

## 2. One-command full reproduction

```bash
bash scripts/reproduce.sh
```

This script:

1. Builds the sandbox image (`pipeline/docker/Dockerfile.sandbox`).
2. Loads bug records from `data/processed/*.jsonl` (already shipped in
   this artifact; regeneration steps below).
3. Runs the **full** ASQA pipeline (`run_pipeline.py`).
4. Runs the two single-agent baselines (`run_baselines.py`).
5. Runs every ablation listed in `pipeline/ablations.py`
   (`run_ablations.py`).
6. Annotates test validity (`evaluation/test_validator.py`) and
   patch correctness (`evaluation/patch_validator.py`).
7. Computes the full metric suite (`evaluation/kpi_calculator.py`).
8. Runs paired statistical tests with bootstrap CIs and BH correction
   (`evaluation/statistical_tests.py`).
9. Writes summary CSVs + JSON to `evaluation/results/`.

## 3. Project layout

```
asqa/
├── data/
│   ├── loaders/          # BugsInPy / Defects4J / SWE-bench / benign loaders
│   ├── processed/        # JSONL benchmark splits (gt_is_bug labelled)
│   └── raw/              # Source benchmark trees (gitignored)
├── pipeline/
│   ├── state.py          # ASQAState (TypedDict)
│   ├── graph.py          # Full 5-agent LangGraph
│   ├── ablations.py      # Structural variants of the graph
│   ├── agents/           # The five agent nodes
│   └── docker/           # Sandbox runner + Dockerfile
├── baselines/
│   ├── single_agent_gpt4o.py
│   ├── single_agent_claude.py
│   ├── multistep_prompting.py    # AgentCoder-style sequential prompting
│   └── diff_heuristic.py         # Non-LLM floor
├── evaluation/
│   ├── kpi_calculator.py         # Precision/Recall/F1/Spec/FPR/FNR, test/repair/reliability/cost
│   ├── test_validator.py         # Compile, repro, fix-pass, flaky annotations
│   ├── patch_validator.py        # Plausible vs correct patch annotations
│   ├── statistical_tests.py      # Bootstrap CIs, BH-corrected p-values
│   └── cost_tracker.py           # Per-agent token / USD accounting
├── docs/
│   └── THREAT_MODEL.md           # Operational risks & controls
└── scripts/
    └── reproduce.sh              # One-command artifact reproduction
```

## 4. Environment variables

Defined in `.env.example`:

```
AZURE_OPENAI_API_KEY=...
AZURE_OPENAI_ENDPOINT=https://<your-endpoint>.openai.azure.com/
ANTHROPIC_API_KEY=...
ASQA_DOCKER_TIMEOUT=120
ASQA_DOCKER_MEM_LIMIT=512m
RESULTS_PATH=./evaluation/results
PROCESSED_DATA_PATH=./data/processed
ASQA_SEED=42
```

`ASQA_SEED` controls Python `random`, `numpy.random`, and any
LLM-deterministic flags we set. LLM outputs are not bit-reproducible
across runs even at `temperature=0`; the paper reports point estimates
*with bootstrap CIs* to account for this.

## 5. Datasets

| Dataset           | Records (test split) | gt_is_bug | Notes |
| ----------------- | -------------------- | --------- | ----- |
| BugsInPy          | shipped              | True      | Concentrated in Keras (see Table C in paper) |
| Defects4J         | shipped (subset)     | True      | Subset only; not yet evaluated end-to-end |
| SWE-bench Verified| shipped (subset)     | True      | Subset only; not yet evaluated end-to-end |
| Benign controls   | regenerate locally   | False     | `python data/loaders/benign_loader.py mine ...` |

Benign records are NOT shipped pre-built because the mining script needs
the cloned repository trees in `data/raw/`. Regenerate with:

```bash
python -m data.loaders.benign_loader mine \
    --repo data/raw/bugsinpy/projects/keras:keras:python \
    --out data/processed/benign_records.jsonl \
    --per-category-cap 50
```

## 6. Reproducing every paper artefact

| Paper artefact                  | Command                                            |
| ------------------------------- | -------------------------------------------------- |
| Main result (Table V)           | `python run_pipeline.py && python -m evaluation.kpi_calculator` |
| Baselines (Section V-B)         | `python run_baselines.py`                          |
| Ablations (Section V-F, Table B)| `python run_ablations.py`                          |
| Stat. tests (Section V-D)       | `python -m evaluation.statistical_tests asqa.jsonl baseline.jsonl --out tests.json` |
| Cost analysis (Section V-E)     | Re-run pipeline; per-agent breakdown is written to `kpi_summary_per_agent_tokens.csv` |

## 7. Determinism caveats

LLM-based systems are not bit-deterministic. We control the controllable:

- Temperature 0 on all calls.
- Seeded numpy bootstrap (`rng_seed=0` in `statistical_tests.py`).
- Stable record ordering by `bug_id` for paired tests.
- Sandbox base image pinned by tag.

The bootstrap CIs in the paper bound run-to-run variance under these
constraints.

## 8. Citation

```bibtex
@misc{asqa2024,
  title  = {ASQA: Autonomous Software QA Agent},
  author = {...},
  year   = {2024}
}
```

## 9. License

MIT

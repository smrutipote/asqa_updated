# Revised Abstract

LLM-based software quality assurance systems frequently fail because a
single monolithic prompt is asked to perform code analysis, test
generation, sandboxed execution, bug reporting, and patch repair at
once. We present **ASQA**, a five-stage multi-agent pipeline that
decomposes these responsibilities into specialised agents coordinated by
a LangGraph state machine with structured-state passing and an
execution-feedback retry loop. ASQA assigns heterogeneous models to the
agents — GPT-4.1-mini for code understanding and bug reporting, Claude
Sonnet 4 for test generation and patch suggestion — and validates every
generated test inside a network-isolated Docker sandbox.

We evaluate ASQA end-to-end on a curated BugsInPy subset
(concentrated in the Keras project) together with a benign-control set
of refactor, documentation-only, test-only, and formatting-only commits
mined from the same repositories. We report precision, recall, F1,
specificity, false-positive rate, valid-test rate, bug-reproduction
rate, plausible-patch rate, and dollar cost per bug. Against
single-agent and multi-step prompting baselines, ASQA improves F1 and
reduces false-positive rate at comparable per-bug cost; an ablation
study isolates the contributions of the retry loop, the sandboxed
Runner, the Bug Reporter, and heterogeneous model assignment.

We do **not** claim end-to-end evaluation on Defects4J or SWE-bench
Verified in this paper; their loaders are included in the artifact for
follow-up work. All code, prompts, Docker images, benchmark splits,
result logs, and a one-command reproduction script are released as an
artifact.

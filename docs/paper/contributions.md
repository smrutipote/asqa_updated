# Revised Contribution Statement (end of Introduction)

This paper makes four contributions:

1. **Architecture.** We introduce ASQA, a five-stage multi-agent
   pipeline that decomposes software quality assurance into
   code-risk analysis, test generation, sandboxed execution,
   bug reporting, and fix suggestion.

2. **Orchestration mechanism.** We implement a LangGraph-based state
   machine with structured-JSON state passing between agents and an
   execution-feedback retry loop that re-invokes the Test Generator
   when the Runner reports a non-zero exit caused by an import or
   syntax error.

3. **Heterogeneous model assignment.** We evaluate the value of
   assigning different LLMs to different agents (GPT-4.1-mini for
   code-understanding and reporting; Claude Sonnet 4 for test and
   patch generation), and compare against homogeneous-GPT and
   homogeneous-Claude ablations of the same pipeline.

4. **Reproducible empirical study.** We report reliability, latency,
   detection, test-quality, repair-quality, and cost results on a
   reproducible BugsInPy subset with benign controls; release a full
   artifact (code, prompts, Dockerfile, benchmark splits, raw outputs,
   evaluation scripts); and identify the additional benchmark coverage
   (Defects4J, SWE-bench Verified) required for broader external
   validity.

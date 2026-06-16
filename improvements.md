Major Improvements and Reviewer Comments

Below improvements are Important

if needed double check if everything is completed as mentioned.


1. Overall Top-Tier Readiness Diagnosis
Current status: promising systems/SE idea, but not yet top-tier ready. The paper has a relevant topic, a clear multi-
agent architecture, and useful engineering results, but top venues such as ASE, ISSTA, FSE, or ICSE will expect
stronger empirical rigor, sharper novelty, cleaner claims, broader benchmarks, reproducible artifacts, and
substantially improved writing.
Dimension Current weakness Top-tier expectation Priority
Problem framing The paper frames ASQA as
autonomous QA but does not clearly
distinguish bug detection, test
generation, repair, and reporting as
separate research tasks.
State the exact research contribution:
orchestration architecture, reliability
mechanisms, benchmark evaluation, and
artifact quality.
Must fix
Empirical validity The abstract and conclusion imply
three benchmark datasets, but the
end-to-end evaluation is limited to
1,500 BugsInPy/Keras records.
Be precise about what was actually
evaluated and avoid overclaiming. Add
Defects4J/SWE-bench subsets if possible.
Must fix
Baseline strength Baselines are weak single-agent
prompts; GPT-4.1-mini predicts every
input as a bug, making 100% BDR
misleading.
Compare against stronger agentic
baselines, repair tools, test-generation
baselines, and ablated ASQA variants.
Must fix
Metrics Bug Detection Rate alone is
insufficient and can reward always-
positive predictions.
Report precision, recall, F1, false-positive
rate, valid-test rate, patch plausibility,
patch correctness, and cost.
Must fix
Reproducibility Docker and LangGraph are described,
but there is no artifact protocol,
repository structure, or reproducibility
checklist.
Release code, prompts, benchmark splits,
container files, and deterministic run
scripts.
High
Writing quality There are grammar errors, repeated
phrases, inconsistent claims, and
formatting issues.
Rewrite in polished academic English with
a tighter technical narrative.
Must fix
2. Major Improvements Needed Before Submitting to ASE/ISSTA/FSE/ICSE
# Improvement Why it matters Concrete action Where to add
1 Correct the
evaluation claim
The paper states or implies
evaluation on BugsInPy,
Defects4J, and SWE-bench, but
the actual end-to-end experiment
uses BugsInPy/Keras only. This is
likely to be flagged immediately
by reviewers.
Rewrite the abstract, methodology,
evaluation, and conclusion to say
exactly what was evaluated. If
possible, add at least a smaller
Defects4J and SWE-bench Verified
subset.
Abstract, IV-A,
V, VI
2 Replace BDR with
proper classification
metrics
Bug Detection Rate is not enough
because an always-bug classifier
can score highly. The GPT
baseline proves this failure mode.
Report precision, recall, F1,
specificity, false-positive rate, false-
negative rate, calibration, and
confusion matrix. Treat GPT-4.1-mini
as high-recall/low-specificity, not
superior.
IV-D, V-B, V-C
3 Add negative/non-
bug examples
All current records appear to be
bug records. Without non-bug
changes, bug detection is not a
realistic classification task.
Build a balanced or realistic open-
world dataset containing bug-inducing
diffs, benign commits, refactors,
documentation-only changes, and
test-only changes.
IV-A, V
4 Validate generated
tests
A top-tier testing paper must show
whether generated tests actually
compile, execute, reproduce the
Add test validity rate, bug
reproduction rate, flaky-test rate,
compile/import error rate, and
V-A, V-C
Top-tier review comments for ASQA paper
bug, and fail for the buggy version
but pass for the fixed version.
generated-test mutation sensitivity.
5 Validate suggested
fixes
The Fix Suggester is a core
ASQA agent, but the paper does
not prove that fixes are correct.
Evaluate patch correctness using
original tests, generated tests,
benchmark ground-truth tests, and
human review. Separate plausible
patches from correct patches.
V, VI
6 Add ablation studies The paper claims multi-agent
specialization helps, but does not
isolate which agents or
mechanisms matter.
Run ASQA variants: no retry, no
Runner, no Bug Reporter,
homogeneous GPT only,
homogeneous Claude only, two-
agent version, and no structured
JSON.
New V-F
7 Use stronger
baselines
Single-prompt baselines are too
weak for top-tier review.
Compare against AgentCoder-style
multi-agent workflow, SWE-agent,
AutoCodeRover, RepairAgent,
ChatDev/CrewAI-style agent
orchestration, and simpler rule-
based/diff-based baselines where
applicable.
V-B
8 Improve statistical
testing
McNemar and sign tests are
useful, but the table and
explanation are currently unclear
and contain formatting errors.
Report confidence intervals, effect
sizes, bootstrap intervals, p-values
with correct notation, and paired
comparisons for each metric.
V-D
9 Add cost and token
analysis
LLM-agent systems are
expensive; top-tier reviewers will
ask about practical deployment
cost.
Report tokens per agent, cost per
bug, total evaluation cost, retries cost,
rate-limit behavior, and cost-quality
trade-off.
V-E
10 Clarify
threat/reliability
model for
autonomous QA
The paper mentions Docker
isolation but does not define
operational risks.
Add a reliability/safety model:
untrusted code execution,
sandboxing, prompt injection via code
comments, malicious repository
content, and data leakage controls.
III-C or IV
11 Release artifact and
replication package
A systems paper without
reproducible artifacts is much
weaker.
Provide GitHub repository, Docker
image, prompt templates, benchmark
split file, evaluation scripts, result
logs, and a README with one-
command reproduction.
Appendix/Artifact
12 Rewrite for academic
precision
Several sentences are
grammatically broken or
imprecise, which reduces
credibility.
Do a full language pass. Use precise
terms: “bug report generation,” “test
execution,” “patch suggestion,”
“completion rate,” and “structured-
output validity.”
Entire paper
3. Reviewer-Style Major Comments
Major Comment 1: Contribution clarity. The paper should state exactly what is novel. At present, it is not clear
whether the contribution is the five-agent architecture, heterogeneous model assignment, retry-based execution loop,
empirical evaluation, or a practical tool. A top-tier paper needs 2-4 explicit contributions in the introduction.
Major Comment 2: Evaluation scope mismatch. The paper says the benchmark corpus includes BugsInPy,
Defects4J, and SWE-bench Verified, but the actual end-to-end experiment appears limited to BugsInPy/Keras. This
mismatch creates a serious validity issue. Either evaluate on all three or rewrite the claims conservatively.
Major Comment 3: Inflated baseline interpretation. The GPT-4.1-mini baseline obtains 100% BDR because it
labels everything as a bug. This should not be framed as strong performance. It is evidence that BDR alone is a
flawed metric. Add precision/specificity and discuss the baseline as over-sensitive.
Major Comment 4: Missing non-bug control set. Because the benchmark appears to contain only real bug
records, the system is not tested on benign changes. A deployment QA system must distinguish real bugs from
harmless changes. Add negative examples.
Top-tier review comments for ASQA paper
Major Comment 5: Test generation is under-evaluated. The Test Generator is central to ASQA, but the paper
does not report whether generated tests are syntactically valid, semantically meaningful, executable, flaky, or
capable of reproducing the original bug. Add direct test-quality metrics.
Major Comment 6: Fix Suggester needs correctness evaluation. The paper says the system suggests fixes, but
does not show whether the fixes repair bugs. A top-tier SE reviewer will expect patch validation against test suites
and, ideally, human assessment.
Major Comment 7: Need ablations to prove architecture. The paper claims multi-agent decomposition improves
reliability, but the current experiments do not prove which part of the pipeline causes the improvement. Add ablation
variants.
Major Comment 8: Need stronger baselines. Single-agent baselines are not enough. Compare against
contemporary agentic coding and repair systems, or at least construct stronger multi-step prompting baselines using
the same models.
Major Comment 9: Reproducibility and artifact. The work is tool-oriented. Submitters should provide code,
prompts, containers, evaluation records, and raw outputs. This will improve credibility and suitability for ASE/ISSTA
artifact evaluation.
Major Comment 10: Writing must be substantially polished. Many sentences are not yet publication quality. Poor
language will make reviewers doubt the rigor of the work even if the idea is good. Rewrite the paper before
submission.
4. Tables to Add Directly into the Paper
Table A: Revised Evaluation Metrics
Metric category Metric Why reviewers expect it
Detection Precision, recall, F1,
specificity
Prevents always-positive systems from appearing
strong.
Detection False-positive and false-
negative rates
Shows practical risk of noisy QA automation.
Test generation Valid test rate Measures whether generated tests compile/import and
execute.
Test generation Bug reproduction rate Measures whether generated tests expose the real
bug.
Repair Plausible patch rate Patch passes available tests.
Repair Correct patch rate Patch matches or is semantically equivalent to ground
truth.
Reliability Structured-output validity Measures JSON/schema compliance per agent.
Efficiency Latency, token cost, dollar
cost, retries
Shows deployment feasibility.
Table B: Required Ablation Matrix
Variant Purpose Expected reviewer value
Full ASQA Reference system Main result.
No retry loop Tests value of Runner -> Test
Generator recovery
Shows whether reliability comes from
retry.
No Runner Removes execution feedback Shows importance of real execution.
No Bug Reporter Direct Fix Suggester from earlier
agents
Tests whether evidence synthesis
matters.
Homogeneous GPT-4.1-mini All agents use GPT Tests heterogeneous assignment.
Homogeneous Claude All agents use Claude Tests model specialization.
Single-agent multi-step
prompt
Stronger baseline than simple
single prompt
Fairer baseline.
ASQA with weaker/no Tests structured-output discipline Explains completion-rate gains.
Top-tier review comments for ASQA paper
structured schema
Table C: Dataset and Claim Consistency Table
Dataset Currently
Actually evaluated end-
Fix needed
mentioned
to-end?
BugsInPy Yes Yes, but appears
concentrated in Keras
Report exact project distribution and avoid
saying broad Python coverage if mostly
Keras.
Defects4J Yes No / not end-to-end Either add a subset or move to “future work
/ corpus preparation.”
SWE-bench Verified Yes No / not end-to-end Do not claim evaluation unless results are
actually reported.
Benign/non-bug
commits
No No Add negative controls to measure false
positives.
5. Section-by-Section Comments
Section Comment to add / address
Abstract Rewrite completely. State the real evaluation scope. Avoid claiming “three
benchmark datasets” if only BugsInPy/Keras was evaluated. Include precision/F1
and patch/test validity metrics once added.
Introduction Add explicit contributions. Example: “We make four contributions: architecture,
execution-retry design, heterogeneous model assignment, and empirical
evaluation.”
Literature Review Add recent agentic software engineering systems and automated program repair
baselines. The current review is too general.
Choice of Methods Justify why LangGraph is necessary compared with a simple sequential script.
Explain design alternatives.
Methodology: Data Give exact project distribution, selection criteria, deduplication, preprocessing, and
whether samples are independent.
Methodology: Baselines Strengthen baselines and define prompts clearly. Include prompt templates in
appendix or artifact.
Evaluation Replace the current BDR-centered evaluation with detection, test, repair, reliability,
and cost metrics.
Error Analysis Make this deeper. Categorize false negatives, false positives, parse failures,
execution failures, hallucinated fixes, and invalid tests.
Statistical Significance Fix notation and explain tests in clear terms. Add confidence intervals and effect
sizes.
Limitations Be more transparent: dataset concentration, lack of non-bug samples, lack of fix
correctness validation, model API dependence, and cost.
Conclusion Avoid overclaiming. State that ASQA is a promising architecture, not yet a proven
general autonomous QA solution across languages and repositories.
6. Suggested Revised Contribution Statement
Suggested replacement text for the end of the introduction:
This paper makes four contributions. First, it introduces ASQA, a five-stage multi-agent pipeline that decomposes
software quality assurance into code-risk analysis, test generation, sandboxed execution, bug reporting, and fix
suggestion. Second, it implements a LangGraph-based orchestration mechanism with structured state passing
and retry loops for execution failures. Third, it evaluates heterogeneous model assignment across GPT-4.1-mini
and Claude Sonnet 4, comparing specialized multi-agent execution against single-agent baselines. Fourth, it
reports reliability, latency, and detection results on a reproducible BugsInPy evaluation subset, while identifying
the additional benchmark coverage required for broader generalization.
Top-tier review comments for ASQA paper
7. Suggested Revised Abstract Direction
Do not use the current abstract as-is. A top-tier abstract should be concise, factual, and honest about scope. It
should include: problem, system, evaluation dataset, strongest result, main limitation, and artifact availability if
applicable.
Abstract element What to say
Problem LLM-based QA systems often fail because monolithic prompts mix analysis, test
generation, execution, and repair.
System ASQA decomposes QA into five specialized agents coordinated by LangGraph.
Evaluation Use the exact benchmark subset actually evaluated.
Results Report detection F1/precision/recall, valid-test rate, patch plausibility, completion
rate, MTTR, and cost.
Caution State limitations rather than implying generality across all benchmarks.
8. Submission Strategy
Venue / track Recommendation What must improve first
ASE research track Best long-term target Stronger baselines, ablations, broader benchmark
coverage, artifact.
ASE tool/demo track Most realistic top-tier-
adjacent target
Working demo, artifact package, clear tool workflow,
reproducible examples.
ISSTA research track Good if reframed around
Generated-test quality, bug reproduction, test validity,
testing
repair validation.
FSE / ICSE Ambitious Major empirical expansion, novelty sharpening,
excellent writing, strong external validity.
Workshop Good near-term path Useful if timeline is short; can mature into main-track
version later.
9. Final Priority Checklist
• Fix the evaluation-scope mismatch before anything else.
• Add non-bug examples and report precision/recall/F1, not only BDR.
• Evaluate generated tests directly: validity, execution, reproduction, flakiness.
• Evaluate suggested fixes: plausible vs correct patches.
• Add ablations proving multi-agent decomposition and retry loops matter.
• Add stronger baselines from agentic software engineering and repair literature.
• Report token/cost/latency breakdown and scaling behavior.
• Release an artifact: code, prompts, containers, splits, raw outputs, logs.
• Rewrite the full paper in polished academic English.
• Make all claims conservative and exactly aligned with results.
Top-tier review comments for ASQA paper
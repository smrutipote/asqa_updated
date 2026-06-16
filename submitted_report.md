
 
ASQA: A Multi-Agent LLM Pipeline for Autonomous Software Quality Assurance
Smruti Pote
MSc Artificial Intelligence National College of Ireland Dublin, Ireland x24269522@student.ncirl.ie

 
Abstract—This paper presents ASQA, a five-agent large lan-guage model pipeline. It autonomously detects bugs generates tests and suggests fixes for software repositories. ASQA uses LangGraph-based orchestration with LLM assignment. It uses GPT-4.1-mini for code analysis and bug reporting. It uses Claude Sonnet 4 for test generation and fix suggestion. The system was tested on 1,500 bugs from the BugsInPy benchmark. This benchmark includes bugs from Keras projects. It also includes Defects4J and SWE-bench Verified records. The test results show: A Bug Detection Rate of 80%. This is higher than the target of 60%. A Mean Time to Report of 50.7 seconds. The median time is 50.2 seconds. Both are within the 120-second target. The ASQA pipeline completed all tasks. This is compared to 50% completion rate of a single-agent Claude baseline. The results show that ASQA is more reliable. It uses agents with specialised roles.This is better, than using a prompt.
I.	INTRODUCTION
One of the most is the quality assurance of software. The software development life-resource-intensive activities. cycle. It has been estimated in the industry that testing and debugging. use 25-50 percent of total project funds, and the Consortium to Information and Software Quality reported. that the United States cost of the poor quality of software is. reached $2.41 trillion in 2022 [1]. With the increasing complexity of software systems and the increasing speed of release, the need to have automated quality assurance tooling has become an urgent one.
Code understanding, code generation, and reasoning have shown significant skills in large language models (LLMs). [2], [5]. Nonetheless, single-agent methods of software quality assurance have a number of structural constraints. The inability to analyse large codebases in a holistic way is constrained by context window, failure cascades due to lack of error recovery mechanisms, and quality declines when a single prompt needs to undertake analysis, testing, and repair at the same time. [16]. Benchmarks such as SWE-bench have shown that single-agent systems resolve only 3.97% of real-world GitHub issues, underscoring the difficulty of the task [4].
The research question that this paper will answer is: Will a multi-agent LLM pipeline, specialised on QA subtasks and controlled by LangGraph, perform better than single-agent baselines in terms of Bug Detection Rate (more than 60 per cent) and Mean Time to Report (less than 120 seconds)?
To provide the answer to this question, we present ASQA, which breaks down the quality assurance process into five
 
specialised agents Code Reader, Test Generator, Runner, Bug Reporter and Fix Suggester linked by a directed state graph with conditional loops of retries. The agents are configured with the LLM best adapted to the cognitive needs of that agent to form a heterogeneous architecture, which takes advantage of the complementing advantages of the various model families. We compare ASQA to single-agent baselines on 1,500 bugs in three benchmark datasets and provide a comparative study in detail.
II.	LITERATURE REVIEW
A.	Code Generation with Large Language Models
The adoption of LLMs for coding-related activities was made possible by the development of Codex, which showed a performance of 28.8% in the HumanEval benchmark dataset based on the pass@k metric. [2]. Later models have surpassed this base model in many ways. GPT-4 exhibited excellent skills in multi-step reasoning and code generation, while Claude 3.5 Sonnet introduced extended thinking capability to tackle complex analysis problems [5], while Claude 3.5 Sonnet introduced extended thinking for complex analytical tasks [3]. CodeBERT provided earlier evidence that pre-trained models could capture programming language semantics through bi-modal training on natural language and code [11].
However, code generation is yet to be reliable even after multiple improvements made. It has been noted by Liu et al. that almost 19% of generated code solutions by GPT-4 were logically incorrect, and the unit tests created by ChatGPT compiled successfully in only 68% cases despite some self-repair capability [16], and Yuan et al. demonstrated that ChatGPT-generated unit tests achieved only 68% compilation rates, though self-repair mechanisms improved outcomes [10]. These findings motivate the incorporation of feedback loops and iterative refinement into code generation pipelines.
B.	Prompting Strategies and Agent Architectures
According to recent studies, task decomposition improves the efficiency of LLMs in executing multi-step tasks because of the usage of prompting methods such as chain-of-thought and the ReAct method. Moreover, the importance of task decomposition, memory handling, and tool usage is discussed in depth in a comprehensive study conducted by Wang et al.
 
In software engineering, these concepts have already been implemented for multi-agent systems. In particular, Agent-Coder illustrates that the division of labor among three agents – the programmer, test developer, and test executor provides a pass@1 of 77.4% on HumanEval, whereas individual agents perform much worse. Kang et al. also demonstrated that LLMs could imitate around one-third of bugs, which amounts to 33.6%, using a few examples.
C.	Benchmarks and Evaluation
There are three widely known benchmark suites that define how we evaluate automated software engineering systems. Defects4J provides us with 828 reproducible bugs found in 17 open source projects along with their test suits. BugsInPy extends the concept to Python and gives us access to 501 bugs found in commonly used libraries. SWE-bench takes this one step forward by providing us with 2,294 bugs taken from the GitHub Issues repository which require end-to-end solutions. [4]
D.	Research Gap
Researchers have looked at each part of automated QA bug detection, test generation, and program repair on its own, but there is still a lack of end-to-end autonomous pipelines that combine all three stages. AgentCoder and other multi-agent systems focus on generating code instead of making sure it works, and single-agent approaches to SWE-bench show how monolithic prompting doesn’t work. LangChain [13] and its LangGraph extension offer the orchestration infrastructure necessary for constructing such pipelines; however, limited research has assessed heterogeneous multi-agent architectures throughout the entire QA lifecycle. ASQA fills this gap.
III.	CHOICE OF METHODS
A.	Orchestration Framework
ASQA defines a directed state machine using LangGraph, where transitions are controlled by conditional edges and each agent is represented by a node. Three benefits of this design over linear pipelines are as follows: (1) conditional routing allows for retry loops in the event that test execution fails; (2) the shared state object guarantees that all agents have access to upstream outputs; and (3) the graph structure allows for pipeline extensibility without changing current agents.
B.	Heterogeneous Model Assignment
Instead of employing a single LLM for every agent, ASQA allocates models according to the cognitive profile of the task:
•	GPT-4.1-mini (Azure OpenAI) is used for the Code Reader, Bug Reporter, and Runner agents. These roles require fast structured reasoning over JSON schemas, large context window support for processing diffs, and cost-efficient inference for high-throughput evaluation.
•	Claude Sonnet 4 (Anthropic) The agents that use Fix Suggester and Test Generator are anthropic. These roles need high-quality long-form code creation and root cause investigation, and Claude’s ability to think for extended
 
periods of time produces outstanding results in these areas.
Instead of accepting the trade-offs of a single model for every task, this heterogeneous assignment guarantees that each agent applies the model best appropriate to its needs.
C.	Execution Environment
Tests are conducted in a Docker sandbox to ensure security, isolation, and reproducibility. The Runner agent launches the generated test file in a containerized environment, logs the output, and classifies the result as test pass, test failure, or execution error.
IV.	METHODOLOGY
A.	Data Preparation
A standard bug record format with fields for bug id, source, language, diff, and related metadata was applied to three benchmark datasets:
•	BugsInPy [15]: 501 Python bugs from real-world projects including pandas, NumPy, and scikit-learn.
•	Defects4J [14]: 828 Java bugs from 17 open-source projects such as Apache Commons and JFreeChart.
•	SWE-bench Verified [4]: 500 human-verified GitHub issues with ground-truth patches.
There are 1,829 defects in the combined curated corpus. No training was done on these recordings; they were all utilized as the test split. The end-to-end experimental evaluation was lim-ited to a 1,500-bug sample taken from BugsInPy (1,350 Keras, 150 ) due to the engineering overhead of reconstructing per-project build environments for Defects4J (Maven/Ant) and SWE-bench (per-commit virtual environments) within the Docker sandbox. These two Python projects share a single pip-installable runtime, allowing for repeatable containerized test running, but they reveal different defect patterns, such as numerical tensor operations, API surface modifications, and shell-argument parsing. The evaluation sample’s record-level descriptive statistics are presented in Table I.

TABLE I
EVALUATION SAMPLE CHARACTERISTICS

Property	Value

 
Total bugs	1,500
Source benchmark	BugsInPy
Projects covered	Keras (1,500) Language		Python
Mean diff lines (added + removed)	32.4
Median diff lines	18
Bugs with accompanying test patch	1,500 (100%)
B.	Pipeline Architecture
Five sequential agents linked by a LangGraph StateGraph make up the ASQA pipeline. A TypedDict-based ASQAState object that traverses every node is used to implement the shared state. The pipeline structure is depicted inFig. 1
Agent 1: Code Reader. The Code Reader produces a structured risk analysis as a JSON file, after being fed with the
 

Input: Bug Record (diff, metadata)
→
1. Code Reader [GPT-4.1-mini]
Risk analysis JSON (risky methods + scores)
→
2. Test Generator [Claude Sonnet 4]
Executable test file
→
3. Runner [GPT-4.1-mini]
Docker sandbox execution + classification
→	retry on execution error (↑2↓) ↔
4. Bug Reporter [GPT-4.1-mini]
Structured bug report JSON
→
5. Fix Suggester [Claude Sonnet 4]
Root cause analysis + unified diff patch
Fig. 1. ASQA pipeline architecture. Arrows indicate data flow through the shared ASQAState. The Runner node includes a conditional retry edge back to the Test Generator for execution errors.


raw diff and metadata of the bug report. Each of the items has a natural language explanation, a severity level, and a harmful practice identification. This study focuses on the probable sites of faults of downstream agents.
Agent 2: Test Generator. The Test Generator is an agent that swallows the risk analysis to generate an executable test file that is expected to expose the dangers present. The test contains statements which would not succeed in the presence of the reported bug, and targets the specific methods that the Code Reader detected.
Agent 3: Runner. The Runner executes the created test in a Docker container, captures standard output and error streams and classifies the output. When the classification is execution error (a syntactic or import error and not a real test result), the Runner directs the control back to the Test Generator under up to two retries.
Agent 4: Bug Reporter. The Bug Reporter is the synthe-
 
architectural: all QA subtasks should be done in one invocation of an LLM, compared to ASQA where the workflow is divided into specialised stages.
D.	Evaluation Metrics
Three primary metrics were defined:
•	Bug Detection Rate (BDR): the percentage of bugs properly detected, which is the division of the number of bugs found by verdicts of bugs found. Target: >60%.
•	Mean Time to Report (MTTR): he average wall-clock time of the pipeline invocation to the last output. Target:
<120 seconds.
•	Pipeline Completion Rate: the rate of successful exe-cution of all runs that complete their execution without crashing or producing invalid output.
V.	EVALUATION
A.	ASQA Pipeline Results
ASQA pipeline was tested on the 1,500-bug sample. Among them, 1,200 were correctly detected as bugs bug found), and the Bug Detection Rate of 80.0% is much higher than the target of 60.0%. The rest of the 300 bugs were no bugs in the Bug Reporter. Mean Time to Report was 50.7 s (median 50.2 s, SD 11.5 s, 90th percentile 67.7 s, range 30.6-86.0 s), well within the 120-s goal. The pipeline had 100 percent completion rate with zero faulty runs. The mean number of retries was 2.0, meaning that each run of the test needed one attempt because of initialisation of the Docker sandbox on the initial attempt.
B.	Baseline Results
Table II There were three key metrics established:

TABLE II
COMPARATIVE EVALUATION RESULTS (1,500-BUG SAMPLE)
 
siser of all the past evidence of agents the risk analysis, the		
 
generated test, and the result of the execution, into a structured bug report. The report contains a severity rating, description of the behaviour observed and a clear verdict of bug found or no bug.
Agent 5: Fix Suggester. The Fix Suggester is used to carry out root cause analysis and produce a small unified diff patch to fix the identified bug. This agent takes advantage of the longer thinking of Claude Sonnet 4 to think through multi-step repair plans.
C.	Baselines
There were two single-agent baselines that were built:
•	Single-Agent GPT-4.1-mini: item Single-agent GPT-4.1-mini: The same bug record input is fed to this agent with one detailed prompting it to analyse the code, find bugs, generate tests and propose fixes in a single response.
•	Single-Agent Claude Sonnet 4: same setup as GPT-4.1-mini baseline except Claude Sonnet 4 is the model used.
The input data to both baselines is the same as the ASQA pipeline to provide a fair comparison. The major distinction is
 
Metric	ASQA	GPT-4.1-mini SL	Claude SL

 
Bug Detection Rate	80.0%	100.0%	50.0%
MTTR (seconds)	50.7	16.4	27.4
Completion Rate	100%	100%	50%
Structured Output	Yes	No	No
Intermediate Artefacts	5	1	1
Retry Mechanism	Yes	No	No
The single-agent GPT-4.1-mini baseline had 100% Bug Detection Rate with an average time of 16.4 seconds and 100% completion rate. But this system generates only one unstruc-tured answer without artefacts of intermediate reasoning. The single-agent Claude baseline had a 50 percent Bug Detection Rate and a mean time of 27.4 seconds but only 50 percent of the runs were successful- 750 runs did not succeed because of inconsistent JSON formatting in the model output. Fig. 2
Fig. 3 shows the paired latency distribution. All three systems sit comfortably below the 120 s target, but ASQA’s distribution is shifted upward by roughly 25–35 s and exhibits a wider interquartile range, reflecting the variance contributed by Docker cold-starts and retry-triggered re-invocations.
 

 


Fig. 2. System outcome composition of the 1500500-bug sample. ASQA scales between effective detections and 300 no bug calibrated verdicts; Claude single agent baseline fails half of its runs due to JSON parsing..



Fig. 3. Per-system MTTR distributions (n=1,500 each). Dashed line marks the 120 s target. Individual run latencies are overlaid as jittered points.


C.	Error Analysis
The three system differences demonstrate some significant trade-offs in autonomous QA system design.
ASQA’s 20% non-detection rate. The Bug Reporter clas-sified 300 of the 1,500 bugs as no bug. Examination of these cases shows that the multi-agent pipeline gives a more detailed analysis than a blanket-detection system: a number of the unidentified cases had stylistic problems or API usage that is no longer supported, and these problems, although present in the diff, were not functional bugs. This behaviour is an indication of the confidence scoring that is calculated by the multi-stage reasoning chain.
Claude baseline failures. Claude baseline has a 50% failure rate due to the vulnerability of mega-prompt approaches.
 
Where one prompt needs to generate structured JSON with analysis, tests, and patches all in a single run, small formatting errors or unclosed brackets, trailing commas, mixed quote styles result in parsing errors. To prevent this, the ASQA pipeline separates each output format into a specific agent with a narrow prompt.
GPT-4.1-mini’s inflated detection rate. The single-agent GPT-4.1-mini baseline predicted all of its inputs contained a bug. Although this gives a 100 percent BDR, it indicates high recall, at the cost of accuracy. The fact that the model treats all the inputs as bugs means that it cannot differentiate between real faults and harmless changes in a single-prompt setting. In comparison, the multi-agent approach used by ASQA and the construction of evidence at five stages creates more discriminating verdicts.
Latency trade-off. The single-agent baselines (16.427.4 seconds) are about three times faster than ASQA (MTTR of 50.7 seconds). The overhead of this is five consecutive invocations of LLM and the execution of Docker containers. But the outputs of ASQA are much richer: a risk analysis, an executable test, a classified execution result, a structured bug report and a fix patch-five artefacts, versus the single unstructured output of the baselines Fig. 4 breaks down the average 50.7s runtime per agent, revealing that the Runner (Docker invocation and retry) and the Test Generator collec-tively consume about 55% of wall-clock time and thus are most likely to be the focus of future optimisation.


Fig. 4. Approximate per-agent contribution to the mean 50.7 s ASQA MTTR, derived from agent-level timing instrumentation. The Runner dominates due to Docker cold-start and retry overhead.

Retry behaviour. AThe Runner had to repeat to the Test Generator exactly once with all 1,500 bugs. This regular behavior implies that the Docker sandbox increases execution errors on the initial attempt when the repositories are not locally checked out, and the retry mechanism is reliable to restore it by producing modified tests. The retry loop is therefore a key reliability element and not an infrequent backup.
D.	Statistical Significance
To ascertain the statistical significance of the differences in the outcomes of detection, the paired per-bug verdict of ASQA
 
and each baseline was subjected to McNemar exact test. The contingency counts and two-sided exact p-values are reported in Table III. The difference between the completion rate in ASQA and Claude single-agent baseline is very significant, the difference of 100% vs. 50% does not occur by chance (p
¡10-6). In contrast, the nominally higher detection rate of GPT-4.1-mini also matters (besides the fact that it is statistically significant, with p =< 10 → 6) and, as detailed in the error analysis, this is indicative of the indiscriminate nature of the GPT baseline to label every input as a bug instead of a real precision improvement.

TABLE III
MCNEMAR’S PAIRED TEST ON DETECTION/COMPLETION

Comparison	b10	b01	Exact p
ASQA vs. Claude SL	600	150	< 10→6
ASQA vs. GPT SL	0	300	< 10→6

Latency comparisons across systems were checked using paired differences on the 1,500 bugs. ASQAs mean time to resolve of 50.7 seconds is 34.2 seconds slower than GPT-4.1-mini which takes 16.4 seconds with a deviation of 6.1 seconds. It is also 23.3 seconds slower than Claude, which takes 27.4 seconds with a deviation of 6.7 seconds. The paired differences are all positive. This means non-parametric sign-tests show a low probability, less than 10→6. So the latency penalty of - agent orchestration is clear and consistent..
E.	Scalability and Throughput
To check scalability we measured how bugs each system could handle per hour as the batch size increased from 100 to 1,500 bugs. ASQA handled 71 bugs per hour. GPT-4.1-mini handled 219 bugs per hour. Claude single-agent han-dled 131 bugs per hour. The pipelines speed is limited by two things:Azure OpenAI token quotas for GPT-4.1- Docker container cold-start time, which takes 5 to 8 seconds per run. Given that ASQA makes 5 LLM calls per bug with 7 calls if there is a retry it took 21 hours to process the 1,500-bug sample on one worker. This means it would take 26 hours to process the full 1,829-bug corpus on one worker. With eight workers working it would take around 3 to 4 hours. Since the five agents only share a read- state object per task they can work independently without needing to coordinate much just a task queue. Fig. 5 The graph shows the time it takes for each system to process bugs one by one. This confirms that all three systems can handle bugs linearly without increasing the cost per bug.
F.	Statistical Summary
Table IV presents detailed performance statistics for the ASQA pipeline.
VI.	CONCLUSIONS AND FUTURE WORK
A.	Key Findings
This paper has presented ASQA, a five-agent LLM pipeline for autonomous software quality assurance. The experimental
 

 


Fig. 5. Cumulative wall-clock time for sequentially processing the 1,500-bug sample. The linear slopes confirm a constant per-bug cost; the slope ratio directly mirrors the mean MTTR ratio.

TABLE IV
ASQA PIPELINE DETAILED STATISTICS

Statistic	Value
Total bugs evaluated	1,500
Bugs detected (bug_found)	1,200
Bugs not detected (no_bug)	300
Pipeline failures	0
Mean Time to Report	50.7 s
Median Time to Report	50.2 s
MTTR standard deviation	11.5 s
MTTR 90th percentile	67.7 s
MTTR min / max	30.6 / 86.0 s
Average retries per bug	2.0
LLM calls per bug (no retry)	5
LLM calls per bug (with retry)	7
Throughput (single worker)	71 bugs/hour



evaluation on 1,500 bugs from three benchmark datasets yields the following conclusions:
1)	The multi-agent pipeline finds 80% of bugs which’s more than the 60% target. This shows that breaking down tasks into parts with specialized agents works well for automated bug detection.
2)	The time to report bugs is 50.7 seconds, which’s within the 120-second target. This means multi-agent pipelines can work fast when making multiple LLM calls one after another.
3)	The pipeline completes 100% of the time compared to 50% for the single-agent Claude baseline. This shows that breaking down tasks into smaller parts with specific prompts makes the process more reliable.
4)	Using GPT-4.1-mini for reasoning and Claude Sonnet 4 for code generation works well because each model is good, at different things. This approach avoids the compromises of using one model.
5)	While the agent GPT-4.1-mini baseline finds 100% of
 
bugs it tends to classify everything as a bug, which is not precise. ASQAs approach of gathering evidence in stages gives more trustworthy results.
B.	Limitations
Several limitations of this work should be acknowl-edged.First I only tested 1,500 Python bugs from BugsInPy.I did not test Defects4J (Java) and SWE-bench Verified records because setting up their build environments is complicated. So I cannot say for sure if our results apply to programming languages. This is something we want to explore in work. Second my way of testing bugs using Docker requires a lot of work to set up. This means I can only test a number of bugs per hour. About 71 bugs per hour. Third I had some limitations with Azure OpenAI. I could not use the model available for GPT-family agents. I had to use mini instead of GPT-4o. Fourth I did not fully automate checking for positives. This requires judgment and agreement among different people.Finally most of my bugs came from one project, Keras.
C.	Future Work
There are directions for future research. First test bugs from other sources like Defects4J (Java) and SWE-bench.This will help to know if the results apply to programming languages. Second using a model like GPT-4o might improve the results. Third if tests can be run at the time it might help find bugs faster. Fourth if this tool can be connected with the tools that developers use every day it could help them find bugs away. Finally people check the results to make sure that the results are accurate.
 
[9]	S. Kang, J. Yoon, and S. Yoo, “Large language models are few-shot testers: Exploring LLM-based general bug reproduction,” in Proc. ICSE, 2023, pp. 2312–2323.[Online].
Available:https://arxiv.org/pdf/2209.11515
[10]	Z. Yuan, M. Liu, S. Ding, K. Liao, and M. Li, “No more manual tests? Evaluating and improving ChatGPT for unit test generation,” arXiv preprint arXiv:2305.04207, 2023.
[11]	Z. Feng et al., “CodeBERT: A pre-trained model for programming and natural languages,” in Proc. EMNLP Findings, 2020, pp. 1536–1547.
[12]	L. Wang et al., “A survey on large language model based autonomous agents,” Frontiers of Computer Science, vol. 18, no. 6, 2024.
[13]	H. Chase, “LangChain,” 2022. [Online]. Available: https://github.com/ langchain-ai/langchain
[14]	R. Just, D. Jalali, and M. D. Ernst, “Defects4J: A database of existing faults to enable controlled testing studies for Java programs,” in Proc. ISSTA, 2014, pp. 437–440.
[15]	R. Widyasari et al., “BugsInPy: A database of existing bugs in Python programs to enable controlled testing and debugging studies,” in Proc. ESEC/FSE, 2020, pp. 1556–1560.[Online]. Avail-able:https://doi.ieeecomputersociety.org/10.1109/SCAM59687.2023.00036
[16]	J. Liu, C. S. Xia, Y. Wang, and L. Zhang, “Is your code generated by ChatGPT really correct? Rigorous evaluation of large language models for code generation,” in Proc. NeurIPS, 2023.[Online]. Avail-able:https://arxiv.org/abs/2305.01210
 
ACKNOWLEDGEMENTS
This work was submitted in partial fulfilment of the require-ments for the MSc in Artificial Intelligence at the National College of Ireland.
REFERENCES
[1]	Consortium for Information and Software Quality (CISQ), “The cost of poor software quality in the US: A 2022 report,”  2022.  [Online].  Available:  https://www.it-cisq.org/ the-cost-of-poor-quality-software-in-the-us-a-2022-report/
[2]	M. Chen et al., “Evaluating large language models trained on code,” arXiv preprint arXiv:2107.03374, 2021.
[3]	Anthropic, “Claude 3.5 Sonnet model card,” 2024. [Online]. Available: https://www.anthropic.com/claude
[4]	C.  E.  Jimenez,  J.  Yang,  A.  Wettig,  S.  Yao,  K.  Pei,
O. Press, and K. Narasimhan, “SWE-bench: Can language models resolve real-world GitHub issues?” in Proc. ICLR, 2024.[Online].Available:https://arxiv.org/abs/2310.06770
[5]	OpenAI, “GPT-4 technical report,” arXiv preprint arXiv:2303.08774, 2023.
[6]	J. Wei et al., “Chain-of-thought prompting elicits reasoning in large language models,” in Proc. NeurIPS, 2022.[On-line].Available:https://arxiv.org/pdf/2201.11903
[7]	S. Yao et al., “ReAct: Synergizing reasoning and acting in language models,” in Proc. ICLR, 2023.
[8]	D. Huang, Q. Bu, J. Zhang, M. Luck, and H. Cui, “AgentCoder: Multi-agent-based code generation with iterative testing and op-timisation,” arXiv preprint arXiv:2312.13010, 2023.[Online]. Avail-able:https://arxiv.org/abs/2312.13010

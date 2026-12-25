# ParaLLM: Feedback-Driven Automatic Parallelization of C Kernels with OpenMP

**Authors:** Menna Sherief, Mazen Ahmed Refaei, Ohoud Khaled Abdelazeem, Mohanad Elbehairy, and Zakaria Ahmed Zakaria Hamed

## Abstract

We present ParaLLM, a lightweight pipeline that asks a code language model to transform sequential C kernels into OpenMP functions, compiles and tests each candidate, repairs failures for at most three attempts, and chooses a thread count only for validated code. Six kernels cover independent loops, matrix multiplication, reduction, stencil computation, prefix sum, and histogram updates. We compare the sequential original (V1), GCC automatic parallelization (V2), manual OpenMP (V3), first model attempt (V4), and feedback plus selection (V5). In 18 recorded generation trials, 12 first attempts passed validation and 13 final candidates passed after bounded repair; five required sequential fallback. GCC did not parallelize the six kernels under the tested settings. The original three-size evaluation used a two-physical-core laptop; a separate medium-size rerun on a 20-logical-CPU machine illustrates hardware sensitivity. We retain failures and noisy measurements rather than claiming universal speedup.

**Index Terms:** automatic parallelization, OpenMP, large language models, correctness validation, performance evaluation.

## I. Introduction

Parallelizing a loop requires understanding memory dependence, data sharing, reductions, and synchronization. A wrong transformation can compile and even appear fast while changing the result. Midkiff's treatment of automatic parallelization emphasizes these compiler problems [2]. ParaLLM studies a practical compromise: let a code model propose a transformation, but require compilation and output validation before timing or selection. The course project asks for a sequential codebase, identified opportunities, an automatic method, measured gains, and discussion of the findings [1].

Our research questions are: (RQ1) how does the LLM pipeline compare with GCC automatic parallelization and human OpenMP; (RQ2) does bounded repair increase validated correctness; and (RQ3) can choosing among measured thread counts improve performance over a fixed count? The contribution is an auditable end-to-end pipeline with saved prompts, generated code, diagnostics, outcomes, and raw timing rows. It is a small study of six kernels, not a general-purpose compiler.

## II. Related Work and Parallel Opportunities

Traditional automatic parallelization analyzes loop dependences and legality before transformation [2]. OpenMP exposes programmer decisions through directives, including parallel loops, reductions, and synchronization [3]. LLM-assisted systems such as OMPar show another route to proposing OpenMP constructs, but model output still needs functional checks [4]. ParaLLM uses one existing code model and a bounded repair loop rather than training a model. These systems use different workloads and therefore their published performance numbers are not directly compared with ours.

The six kernels deliberately exercise different hazards. Vector addition has independent iterations. Matrix multiplication can split output rows, but array access and data layout affect speed. Array sum needs a reduction. Moving average reads neighbors and writes separate output positions. Prefix sum has a loop-carried dependence; a naive parallel loop is incorrect. Histogram increments can collide and need synchronization or private bins. The manual OpenMP implementations supply a human reference; an unchanged sequential decision is recorded as a safe abstention, not a parallel speedup.

## III. System Design

The pipeline reads a fixed sequential C function and asks Qwen2.5-Coder 3B for an OpenMP function with the same signature. It saves each prompt, raw response, extracted C file, model metadata, and generation time. GCC compiles the candidate; a test harness compares outputs with the sequential reference across multiple cases and thread counts. A failed compile or validation sends diagnostics back to the model. There are at most three total attempts per generation. If none validates, the result is explicit sequential fallback. No failed candidate is timed as successful parallel code.

The evaluation uses five methods. V1 is the original sequential function. V2 compiles the kernel with GCC auto-parallelization flags. V3 is hand-written OpenMP. V4 is the first model attempt without repair. V5 uses the last validated candidate after repair, then measures eligible thread counts and compares them with sequential. A fresh confirmation run can reject a lucky tuning result. The benchmark driver holds input creation and output checking outside the timed kernel call. Each timing configuration has one warm-up and five measured repetitions; the reported central estimate is the median. The speedup is the sequential median divided by the method median on the same computer and workload. Efficiency divides speedup by the selected thread count.

## IV. Experimental Setup

The primary recorded experiment contains three sizes per kernel: 10,000, 1,000,000, and 10,000,000 elements, except matrix dimensions 128, 512, and 1024. It uses seed 42, one/two/four OpenMP threads, and five timed repetitions. Its recorded environment is an Intel Core i3-1005G1 with two physical cores and four logical CPUs, WSL2, and GCC 15.2.0. The repository records 1,683 raw rows and 333 summary rows for this run. The laptop's limited cores and variable small-workload timings limit performance conclusions.

A separate follow-up reran only the medium sizes on an Intel Core i7-13650HX WSL2 machine with 20 logical CPUs and GCC 15.2.0. It tested one/two/four/eight threads with the same candidate manifest, seed, and repetition count. Its 686 raw rows and 136 summary rows are stored separately. We never divide a timing from one host by a timing from the other host. Candidate generation logs identify a Tesla T4 host, but generation time is excluded from kernel runtime. The complete project test suite on the follow-up machine reported 123 passed and three skipped.

## V. Results and Discussion

Of 18 generation trials (three per kernel), 12 first attempts validated (66.7%). Bounded repair yielded one additional validated candidate, so 13 final candidates validated (72.2%) and five fell back to sequential. All three prefix-sum generations failed validation. These denominators measure candidate correctness, not achieved speedup. Two final candidates were marked safe abstentions because they contained no OpenMP parallel construct. The failure logs and fallback behavior are part of the result.

In the primary timing set, all 54 V2 summary configurations report that GCC did not parallelize the kernel. This is a result under the specific flags and six programs, not evidence that GCC cannot auto-parallelize C generally. On the large size, the three selected V5 vector-add runs report speedups from 1.08 to 1.14, while prefix sum is sequential fallback in all three generations. The selected matrix-multiply runs include a safe abstention and two speedups. Other selected outcomes vary by kernel and generation. Tiny small-size timings sometimes vary by orders of magnitude, so we do not base a broad speedup claim on those rows.

On the stronger follow-up host at medium size, the three selected array-sum runs report speedups of 3.20 to 4.10, and prefix sum again uses sequential fallback. The 18 selected V5 rows include 11 labeled parallel speedups, two safe abstentions, and five fallbacks. The hosts have different CPU capacity; these figures show hardware sensitivity, not a controlled direct host comparison. Selection may improve a particular workload, but selecting from noisy measurements can overfit. Fresh confirmation mitigates that risk without removing it.

The main threats to validity are six small kernels, one input seed in the timing runs, three model generations per kernel, a fixed model and prompts, limited CPU capacity in the primary run, and timing variability under WSL2. Validation covers multiple correctness cases and thread counts, but testing cannot prove freedom from all races or memory errors. We report raw rows and the environment for inspection. Gprof reports are not included in this release, so opportunity analysis is based on dependency reasoning and kernel measurements rather than sampled profile claims.

The kernel-level failure pattern helps explain the aggregate count. Vector addition, matrix multiplication, and array sum each validated all three first attempts. Moving average validated one of three first attempts and two final attempts. Histogram validated two of three. Prefix sum validated none. A first-attempt failure may be a compiler error or a functional mismatch; both are preserved in the candidate records and neither is silently treated as a runtime data point. The one additional success from repair came from moving average. Because repair improved correctness in only one of 18 trials, RQ2 has a modest positive result in this dataset. The experiment does not establish a general repair success rate for other models or programs.

For RQ1, V2 provides an especially important negative result. Its object-code check found no call to the OpenMP runtime in the tested configurations, so its timings should be interpreted as serial compiler output under auto-parallelization flags. A V2 timing slightly faster or slower than V1 may reflect ordinary compiler optimization or noise rather than parallel execution. Manual OpenMP provides a practical upper reference for these kernels, but it is not an oracle for optimal speed. In particular, synchronization in histogram and thread startup costs at small sizes may erase benefits. The correct conclusion is that the LLM pipeline generated some validated parallel candidates where this GCC mode abstained, with performance depending on the kernel and hardware.

For RQ3, the selector compares measured configurations only after correctness validation. Its choice includes the sequential baseline, so a failed or slower parallel option should not force a misleading speedup claim. The primary large-size selected outcomes illustrate this: prefix sum chose fallback for all three generations, while vector addition showed only small gains. The fresh confirmation step is important because a single fast sample can be accidental. Nevertheless, comparing several configurations and selecting the minimum tends to favor lucky timings; the project reports both the tuning observations and the confirmation measurements so that this effect is visible. A stronger study would repeat independent experiment sessions, rather than merely increasing repetitions within one session.

We deliberately avoid averaging the reported speedup values across all kernels. The six functions do different amounts of work and have different memory behavior; a geometric mean would require a clearly justified set of comparable configurations and a consistent treatment of fallbacks. Presenting kernel-specific outcomes is more transparent for this small study. Similarly, a safe abstention can be valuable for correctness, but giving it the same label as an OpenMP transformation would overstate the system's ability to discover parallelism. We therefore keep validation, abstention, fallback, and speedup as separate outcomes throughout the evaluation.

## VI. Conclusion and Future Work

ParaLLM demonstrates a complete generate–compile–validate–repair–select pipeline on six C kernels. Correctness gates are essential: the first-attempt success rate was 12/18, one repair succeeded, and prefix sum required fallback. The recorded experiment also shows that GCC's tested automatic mode abstained and that observed speedup depends strongly on workload and hardware. Future work could increase input seeds, examine race detection, and repeat larger workloads on one controlled machine. The present study supports a narrower conclusion: LLM proposals can be useful when invalid code is rejected and every performance claim remains tied to validated code and a documented host.

## References

[1] CSCI465/ECEN433, “Research Project (Automatic Parallelization),” Fall 2026, course specification supplied with this project.

[2] S. P. Midkiff, *Automatic Parallelization: An Overview of Fundamental Compiler Techniques*. Morgan & Claypool, 2012. Supplied reference book.

[3] OpenMP Architecture Review Board, *OpenMP Application Programming Interface*, https://www.openmp.org/specifications/.

[4] T. Kadosh, N. Hasabnis, P. Soundararajan, V. A. Vo, M. Capota, N. Ahmed, Y. Pinter, and G. Oren, “OMPar: Automatic Parallelization with AI-Driven Source-to-Source Compilation,” 2024, arXiv:2409.14771, https://arxiv.org/abs/2409.14771.

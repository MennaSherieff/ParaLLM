# Literature review

One entry per member. Fields: title, authors, year, link, problem, methodology,
benchmark/metrics, main findings, limitations, relevance to ParaLLM.

---

## M2 — OMPar (2024)

| Field | Entry |
|---|---|
| **Title** | OMPar: Automatic Parallelization with AI-Driven Source-to-Source Compilation |
| **Authors** | T. Kadosh et al. *(verify full author list in the PDF before citing)* |
| **Year** | 2024 |
| **Link** | https://arxiv.org/abs/2409.14771 · code: https://github.com/Scientific-Computing-Lab/OMPar |
| **Problem** | Rule-based source-to-source tools (e.g. AutoPar) and HPC compilers (e.g. Intel ICPC) parallelize only loops they can prove safe, so they miss many parallel loops. |
| **Methodology** | Two trained models in a pipeline: **OMPify** classifies a `for` loop as "needs parallelization: yes/no"; if yes, **MonoCoder-OMP** generates the full OpenMP `#pragma`. Evaluation compiles the code, runs it with more threads and checks the output. |
| **Benchmark / metrics** | HeCBench, test set of **770 loops**. Precision, recall, accuracy against ground-truth labels and with a compile-and-run check. Compared with AutoPar and ICPC. |
| **Main findings** | Accuracy vs. ground truth: **OMPar 74%**, AutoPar 56%, ICPC 62%. With compile-and-run check: **OMPar 86%**, AutoPar 50%, ICPC 49%; recall 85% vs. 6% (AutoPar) and 15% (ICPC). The authors report that over 90% of the loops OMPar parallelized pass compilation and functional tests. *(Numbers from the authors' repository README; verify against the paper.)* |
| **Limitations** | Needs training and a CUDA GPU; OMPify weights only on request. Works one loop at a time and outputs only the pragma, not a full function. No repair when a suggestion is wrong. Possible overlap between HeCBench and the models' training data *(the authors discuss this; verify wording)*. |
| **Relevance to ParaLLM** | We reuse two ideas: (1) **decide first, then generate** — our prompt's STEP A (analyze dependences) before STEP B (write OpenMP); (2) **never trust the model without compile + run checks** — our compile → validate loop. We differ: one off-the-shelf model (Qwen2.5-Coder via Ollama), no training, whole kernel functions, **bounded repair** with compiler/validator feedback (max 3 attempts), sequential fallback, and thread-count selection. We do not reproduce or compare numbers with OMPar (different benchmark and setup). |

---

<!-- Other members: add your entry below (M1 Midkiff, M3 P4OMP, M4 ParEval, M5 zero-shot study). -->

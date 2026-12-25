# ParaLLM

## Current integrated workflow (main, 25 December 2026)

The integrated pipeline is in `main.py`: V1 sequential, V2 GCC automatic
parallelization, V3 manual OpenMP, V4 the first LLM attempt, and V5 bounded
repair plus thread selection. The older member status and preliminary M2 results
below are historical notes, not the current project status.

Requirements: Python 3.10+, GCC with OpenMP, and GNU `nm`; Gprof needs GNU
binutils. Ollama is needed only to generate new candidates. Use the same Linux
machine for all **final correctness checks and V1–V5 timing**. The checked-in
`results/environment.json` identifies the prior four logical CPU WSL2 timing
machine. Candidate generation used a Tesla T4 separately; generation time is
not included in kernel runtime.

```bash
python -m pip install -r requirements.txt
python -m pytest -q tests
mkdir -p results/new_run
cp results/candidates.json results/new_run/candidates.json
python main.py --stage benchmark --threads 1 2 4 --runs 5 --seed 42 --out results/new_run
```

The benchmark command reads `results/new_run/candidates.json`. Run
`python main.py --stage generate` with Ollama to create
new candidates. Keep the generated manifest and timed results together. For
profiling, call `src.profiler.profile_kernel` for each kernel on the timing
machine and save the reports in `results/profiling/`.

The recorded M5 experiment has 18 generation sets: 12 first attempts validated,
13 final candidates validated, one successful repair, and five sequential
fallbacks. Prefix sum has no validated generated candidate. These denominators
must accompany figures and paper claims. The current results use one input seed
(42), so further seeds are needed for stronger correctness evidence. Small
microsecond timings are noisy; interpret medium and large workloads with spread.

The course specification additionally requires a 4–6 page, 10 pt IEEE term
paper. The paper and presentation are separate deliverables and should cite
freshly verified results from the designated timing machine.

An LLM-driven framework for automatic C code parallelization, OpenMP generation, correctness validation, and performance optimization.

Pipeline: sequential C kernel → LLM writes OpenMP → compile → validate → repair (max 3 tries) → choose fastest thread count.

## Status

| Member | Part | Status |
|---|---|---|
| M1 | Kernels (V1), manual OpenMP (V3), C tests, timing drivers | Done (`main`) |
| M2 | LLM engine: `generate()` (V4), `repair()` (V5), prompts, tests | Done (`feature/llm-engine`), not yet joined with M3/M4 |
| M3 | Compiler + feedback loop | Next |
| M4 | Validator + profiling | To do |
| M5 | Benchmark, thread selection, `main.py` | To do |

Versions: V1 sequential · V2 GCC auto · V3 manual OpenMP · V4 LLM first try · V5 LLM + repair + tuning.

## Project structure

```
ParaLLM/
├── benchmarks/                         # M1 
│   ├── common/                         # shared signatures: <name>_seq / <name>_omp
│   │   ├── array_sum.h
│   │   ├── histogram.h
│   │   ├── matrix_multiply.h
│   │   ├── moving_average.h
│   │   ├── prefix_sum.h
│   │   ├── vector_add.h
│   │   └── benchmark.h                 
│   ├── sequential/                     # V1: <name>.c
│   └── manual_openmp/                  # V3: <name>_omp.c
├── src/                                # M2
│   ├── __init__.py
│   └── llm.py                          # generate(), repair(), ReplayClient
├── prompts/                           
│   ├── parallelize.txt                 # generation prompt
│   └── repair.txt                      # repair prompt
├── tests/
│   
├── experiments/
│   ├── m2_b03_comparison.py            # M2 model comparison on B03
│   └── m2_v4_all_kernels.py            # M2 V4 on all six kernels
├── generated/                          # all LLM attempts + results — never edit
│   ├── b03_model_comparison/           # summary.md, seed-1 results, seeds 2–3 results
│   ├── b03cmp-20261216-104824/         # seeds 2–3 attempts
│   ├── v4_all_kernels/                 # summary.md + results, all kernels
│   ├── v4all-20261216-112018/          # 18 V4 attempts (3B)
│   └── llm_real_tests/                 # real-model test runs
├── research/
│   ├── m2_llm_engine.md                # full M2 report
│   ├── dependencies.md                 
│   └── literature_review.md            
├── config.json                         # models, seeds, temperature, prompts, max_attempts
├── requirements.txt
├── .gitattributes                      
└── README.md
```

Kernels: `array_sum`, `histogram`, `matrix_multiply`, `moving_average`, `prefix_sum`, `vector_add`.
Planned: `src/compiler.py`, `src/feedback.py` (M3) · `src/validator.py`, `src/profiler.py` (M4) · `src/benchmark.py`, `src/optimizer.py`, `main.py` (M5).

## Setup (no Ollama needed)

Needs Python 3.10+ and GCC with OpenMP.

```bash
git switch feature/llm-engine
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python -m pytest -v tests/                            # 37 pass, 2 real-model tests skipped

gcc -O3 -fopenmp tests/test_array_sum.c benchmarks/sequential/array_sum.c \
    benchmarks/manual_openmp/array_sum_omp.c -o test_array_sum -lm
OMP_NUM_THREADS=4 ./test_array_sum                    # "All tests PASSED"
```

## Using the LLM engine

```python
from src import llm
src = open("benchmarks/sequential/array_sum.c", encoding="utf-8").read()

v4 = llm.generate("array_sum", src, 1)                                   # attempt 1 = V4
v5 = llm.repair("array_sum", src, v4.code, diagnostics, 2,               # attempt 2 or 3 = V5
                generation_id=v4.generation_id, model=v4.model, run_id=v4.run_id)
```

- `generation_id` 1/2/3 → seed 1/2/3. Default model = first in `config.json`.
- Max 3 attempts: `repair(attempt=4)` → `max_attempts_exceeded`, model not called. All fail → use sequential code.
- `ok=True` = LLM-side checks only (code block, name `<name>_omp`, same signature, no forbidden calls). **Not compiled, not validated.**
- `ok=False` → don't compile; pass `reason` + `warnings` as `diagnostics`.
- `diagnostics` = plain text: GCC errors or validator message.
- Compile: `gcc -O3 -fopenmp -I benchmarks/sequential tests/test_<name>.c benchmarks/sequential/<name>.c <v4.files["c"]> -lm`
- Never edit attempt files. Save your results in your own file, e.g. `attempt1.outcome.json`.

Each attempt is saved in `generated/<run_id>/<model>/<kernel>/gen<g>/` as `attemptN.prompt.txt`, `.raw.txt`, `.c`, `.json`
(model, digest, seed, temperature, prompt hashes, load/generation time, tokens/s, errors, checks).

### Without Ollama: `ReplayClient`

```python
bad = open("generated/b03_model_comparison/seed1_smoke_20261216/qwen2.5-coder_1.5b/response_raw.txt",
           encoding="utf-8").read()                      # real answer that does NOT compile
fixed = open("tests/fixtures/llm/fixed_repair.txt", encoding="utf-8").read()

client = llm.ReplayClient([bad, fixed])
v4 = llm.generate("array_sum", src, 1, client=client, run_id="offline-test")
v5 = llm.repair("array_sum", src, v4.code, "<gcc error>", 2, generation_id=1,
                run_id="offline-test", client=client)
```

Results are marked `host = "replay://offline"`. Delete `generated/offline-test/` before committing.
More test answers: `tests/fixtures/llm/` (wrong signature, `main()`, two blocks, no code, …).

**Real failing V4 answers (3B) for testing the repair loop:** `generated/v4all-20261216-112018/qwen2.5-coder_3b/<kernel>/gen<g>/attempt1.raw.txt`

| Kernel | gen | Failure |
|---|---|---|
| `moving_average` | 1 | compile: `'sum' undeclared` |
| `prefix_sum` | 1 | compile: `unterminated comment` |
| `prefix_sum` | 2 | compiles, **wrong result** at 2/4/8 threads |
| `prefix_sum` | 3 | compile: `'sum' undeclared` |
| `histogram` | 3 | compile: `'i' undeclared` |

### With Ollama (optional)

```bash
ollama pull qwen2.5-coder:1.5b      
ollama pull qwen2.5-coder:3b        
ollama pull qwen2.5-coder:7b       
PARALLM_REAL_OLLAMA=1 python -m pytest -v tests/test_llm_real.py
python experiments/m2_b03_comparison.py --seeds 2 3   # new run, never overwrites
python experiments/m2_b03_comparison.py --summarize
python experiments/m2_v4_all_kernels.py --model qwen2.5-coder:3b
python experiments/m2_v4_all_kernels.py --summarize
```

All `instruct`, `Q4_K_M`, Ollama 0.40.22. Settings in `config.json`: temperature 0.2, seeds 1/2/3, `num_ctx` 8192.
Larger model (e.g. 14B on Colab): `config.json → llm.optional_models`; keep Colab timing separate.

## Results so far

- **M1:** all 6 C tests pass at 1, 4, 8 threads. Prefix sum and vector add get almost no speedup (memory-bound).
- **M2, B03 (array sum), preliminary** — 3 seeds, first try, no repair:

| Model | Generation Time | Tokens/sec | Compilation | Correctness |
| ----- | --------------: | ---------: | ----------- | ----------- |
| 1.5B | 1.1 s | 76.6 | 2/3 pass | 2/3 pass (1 not tested) |
| 3.1B | 3.8 s | 45.9 | 3/3 pass | 3/3 pass |
| 7.6B ¹ | 31.6 s | 7.1 | 3/3 pass | 3/3 pass |

¹ seed 1 first failed to load (out of memory, kept); retry worked. B03 is the easiest kernel — not enough to choose a model.
Details: `generated/b03_model_comparison/summary.md`, `research/m2_llm_engine.md`.

- **M2, all six kernels, 3B, preliminary** — 3 seeds, first try (V4), no repair:

| ID | Kernel | Compiled | Correct | Avg gen time |
|---|---|---|---|---:|
| B01 | vector_add | 3/3 | 3/3 | 4.8 s |
| B02 | matrix_multiply | 3/3 | 3/3 ² | 7.8 s |
| B03 | array_sum | 3/3 | 3/3 | 3.5 s |
| B04 | moving_average | 2/3 | 2/3 | 7.5 s |
| B05 | prefix_sum | 1/3 | **0/3** | 17.4 s |
| B06 | histogram | 2/3 | 2/3 | 6.0 s |
| **Total** | | **14/18** | **13/18** | |

² 1 of 3 has no OpenMP (safe abstention: correct, no speedup). Correctness = M1's `test_<kernel>` at 1/2/4/8 threads
(temporary M2 check, not M3/M4). Details: `generated/v4_all_kernels/summary.md`

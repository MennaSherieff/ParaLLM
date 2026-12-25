# ParaLLM

ParaLLM transforms six sequential C kernels into OpenMP candidates using one
code model, compiles each candidate, validates full outputs, attempts bounded
repair, and selects a measured thread configuration. It compares five methods:
V1 sequential, V2 GCC automatic loop parallelization, V3 manual OpenMP, V4 the
first LLM attempt, and V5 validated repair plus selection.

## Requirements and tests

Use Linux or WSL2 with Python 3.10+, GCC with OpenMP, GNU `nm`, and `gprof`.
Ollama is needed only for new model generation. Install Python requirements
with `python -m pip install -r requirements.txt`, then run:

```bash
python -m pytest -q tests
```

The complete test suite on the separate i7 WSL2 host reported 123 passed and
three skipped (real-model tests need Ollama). The six sequential and manual
OpenMP kernels are in `benchmarks/`; the pipeline is in `main.py` and `src/`.
Loop-level reasoning is in `research/dependencies.md`.

## Reproduce timing

Run all methods used in a particular comparison on the **same computer**.
Copy the saved candidate manifest into a new result directory before timing:

```bash
mkdir -p results/new_run
cp results/candidates.json results/new_run/candidates.json
python main.py --stage benchmark --threads 1 2 4 --runs 5 --seed 42 --out results/new_run
```

`python main.py --stage generate` creates fresh candidates with Ollama. It
requires the model configured in `config.json`. Do not combine timings from
different hosts in one speedup calculation. `results/` holds the primary run
on a four-logical-CPU i3 WSL2 laptop (three sizes); `results/medium_wsl_20cpu/`
holds a separate medium-only run on a 20-logical-CPU i7 WSL2 machine. Each has
an `environment.json`. The generation logs identify a Tesla T4 host, which is
separate from kernel timing.

The saved candidate manifest has 18 generation trials: 12 first attempts and
13 final candidates validated, one successful repair, and five sequential
fallbacks. Prefix sum has no validated generated candidate. The timing sets
use seed 42 and five repetitions. Small-kernel times can be noisy; inspect
raw rows and spread before making performance claims. GCC V2 abstained in the
recorded configurations; this does not mean GCC never parallelizes C.

## Profiling, paper, and slides

Run `python analysis/run_profiles.py` in Linux/WSL2 to create sequential
Gprof reports. The checked-in reports under
`results/profiling/local_wsl_20cpu/` come from the i7 machine, with `-O2 -pg`
instrumentation, separate from the uninstrumented `-O3` timing runs.

The paper source is `paper/ParaLLM_paper.md`; `paper/ParaLLM_ieee.tex` uses the
IEEEtran conference class. The final PDF is `paper/ParaLLM_paper.pdf`, and the
presentation is `presentation/ParaLLM_presentation.pptx`. The course requires
a 4–6 page, 10 pt IEEE paper. Keep the results and limitations in these
deliverables aligned with the recorded CSVs.

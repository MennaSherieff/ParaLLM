# M5: benchmarking, thread selection, integration

- `main.py --stage generate`: M2 engine + M3 loop + M4 validator for each kernel and generation
  (needs Ollama). Writes `results/candidates.json`.
- `main.py --stage benchmark`: times V1-V5 with `benchmarks/driver/timing_driver.c` (GCC only).
  Writes `results/experiments.csv`, `results/summary.csv`, `results/environment.json`.
- `analysis/plot_results.py`: writes the figures to `figures/`.

Timing: 1 warm-up + 5 runs, median. Selection is the fastest correct configuration over the thread
set plus sequential, then confirmed with fresh runs. V4 is the first attempt at the maximum thread
count. Failed generations count as sequential fallback, never as LLM success.
All final timing should come from one machine; see `results/environment.json`.

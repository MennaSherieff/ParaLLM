# Seed 1 B03 smoke test (2026-12-16) — archived unchanged

These files were made by `smoke_b03.py` (a one-off script, before `src/llm.py` existed).
Same prompt file (`prompts/parallelize.txt`, sha256 369ed19e…), temperature 0.2, seed 1,
num_ctx 8192, num_predict 2048, Ollama 0.40.22.

Compile/validation here: `gcc -O3 -fopenmp -Wall -Wextra` with Member 1's
`tests/test_array_sum.c` + `benchmarks/sequential/array_sum.c` + the generated file, run with
OMP_NUM_THREADS = 1, 2, 4, 8. This is an M2 experiment check, NOT the M3/M4 pipeline.

## Run 1 (`results_run1_all_models.json`, `run1.log`)
- 1.5B: generated; compile FAILED (stray `c` line before the includes).
- 3B: generated; compiled; PASS at 1/2/4/8 threads.
- 7B: **FAILED — no answer.** The script did not save the API error (bug in the script, fixed
  later in llm.py). A separate diagnostic call right after gave:
  `llama-server process has terminated: ... failed to allocate CUDA_Host buffer of size 2810345472`
  (not enough free RAM: ~0.8 GB free). This failure is kept here; it was not deleted.

## Run 2 (`results_run2_7b_retry.json`) — 7B retry, same settings
After closing other programs (free RAM ~1.8 GB): 7B generated; compiled; PASS at 1/2/4/8 threads.
Note: `qwen2.5-coder_7b/response_raw.txt` was written by the retry. The failed run-1 file at
that path was empty (no answer), so no model text was lost.

## Counting rule used in the comparison
The 7B seed-1 generation is reported as "1 API failure (out of memory), then a successful retry".
The failure is not hidden; quality columns use the retry answer and say so.

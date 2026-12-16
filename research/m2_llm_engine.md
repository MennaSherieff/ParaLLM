# Member 2 — LLM Engine: report and handover

Branch: `feature/llm-engine` (from `main`; `develop` did not contain Member 1's work).
Status date: 2026-12-16.

## 1. What was implemented

| File | What |
|---|---|
| `src/llm.py` | LLM engine: Ollama client, offline `ReplayClient` (no Ollama needed), prompt filling, code extraction, LLM-side rule checks, saving of every attempt, `generate()` (V4) and `repair()` (V5) |
| `prompts/parallelize.txt` | generation prompt (general; no benchmark-specific recipes) |
| `prompts/repair.txt` | repair prompt (same 9 rules + original code, failed code, error text, attempt number, `/* FIX */`) |
| `config.json` (`llm`, `feedback.max_attempts`) | models, seeds, temperature, context, timeout, prompt files; optional 14B entry (disabled) |
| `tests/test_llm.py`, `tests/fixtures/llm/` | 37 unit tests with a fake Ollama (no model loaded) |
| `tests/test_llm_real.py` | 2 real-Ollama tests, skipped unless `PARALLM_REAL_OLLAMA=1` |
| `experiments/m2_b03_comparison.py` | B03 model comparison (generation + a temporary M2 compile/correctness check) |
| `experiments/m2_v4_all_kernels.py` | V4 for all six kernels with one model (same temporary check) |
| `generated/` | all saved attempts and experiment results (never overwritten) |

**Scope.** `llm.py` only talks to the model, checks the answer and saves it.
It does **not** compile or validate. `Candidate.ok == True` means "passed LLM-side checks"
(format, function name, signature, forbidden calls); every saved JSON says this in `checks_scope`.

**Models** (Ollama 0.40.22, all `instruct`, `Q4_K_M`, same family):

| Size | Tag | Weights digest | GPU/CPU on this laptop |
|---|---|---|---|
| 1.5B | `qwen2.5-coder:1.5b` | `29d8c98fa6b0…` | 100% GPU |
| 3.1B | `qwen2.5-coder:3b` | `4a188102020e…` | 100% GPU |
| 7.6B | `qwen2.5-coder:7b` | `60e05f210007…` | ~58% CPU / 42% GPU |

Laptop: i5-12450H, 7.7 GB RAM, RTX 2050 4 GB. Settings: temperature 0.2, seeds 1/2/3, `num_ctx` 8192,
`num_predict` 2048, timeout 600 s.

## 2. Tests and results

| Test set | Kind | Result |
|---|---|---|
| `tests/test_llm.py` | fake Ollama (unit) | **37 passed** |
| `tests/test_llm_real.py` | real Ollama, 1.5B | **2 passed** (real generation on B03; unknown model → `api_error`) |
| Member 1 C tests (`tests/test_*.c`) | unchanged, re-run as a check | **6/6 pass** (4 threads) |

Covered by unit tests: good answer, text outside the block, two blocks (expected function chosen),
two blocks both defining the function (`ambiguous_output`), no code, truncated answer, wrong name,
wrong signature, wrong return type, return type on its own line, `main()` / `system()` rejected,
forbidden words inside comments ignored, the 3 real B03 answers, API error on load and on generate,
timeout, separate load time (also with Ollama's real load reply, which has no `load_duration`),
model loaded once, reload detection, seeds per generation, prompt fully filled, both prompt hashes,
exact prompt saved, V4 files byte-for-byte unchanged after repair, repair attempts 2 and 3 allowed,
attempt 4 refused without calling the model, never overwrite (checked before the model call),
agreed 5-argument `repair()` call, optional-model host/hardware from config, offline `ReplayClient`.

**Not done:** end-to-end validation. Nothing here has been integrated with Member 3's compiler
or Member 4's validator.

## 3. B03 model comparison (PRELIMINARY)

See `generated/b03_model_comparison/summary.md` (full per-attempt table).

Same B03 source, prompt (`parallelize.txt` sha256 `369ed19e…`), temperature 0.2, `num_ctx` 8192,
seeds 1/2/3, first attempt only (V4, no repair). Averages over the 3 seeds.

| Model | Generation Time | Tokens/sec | Compilation | Correctness |
| ----- | --------------: | ---------: | ----------- | ----------- |
| 1.5B | 1.1 s | 76.6 | 2/3 pass | 2/3 pass (1 not tested) |
| 3.1B | 3.8 s | 45.9 | 3/3 pass | 3/3 pass |
| 7.6B ¹ | 31.6 s | 7.1 | 3/3 pass | 3/3 pass |

Generation time = Ollama `eval_duration` (load excluded). Correctness = Member 1's `test_array_sum`
passes at 1, 2, 4 and 8 threads (temporary M2 check, not M3/M4). "Not tested" = the seed-1 1.5B
answer did not compile (stray `c` line), so it could not be run.
¹ Seed 1 first failed to load (out of memory, API error, kept); a retry with the same settings
worked and is used for the quality columns. Seeds 2–3 had no failures.

**Preliminary conclusion (B03 only — not a project decision):**
- Fastest: 1.5B (about 3.5× faster than 3B and about 29× faster than 7B per answer).
- Most reliable on B03: 3B and 7B (3/3 compiled and correct). 1.5B failed once on formatting,
  not on OpenMP logic. 3B also followed the ANALYSIS-comment rule best (2 of 3 at the top).
- Is the 7B worth its time? On B03, no: it gave the same correct code as the 3B and took about 8×
  longer, partly on the CPU. B03 is too easy to show a quality difference; B05 (prefix sum) and
  B06 (histogram) must decide this.


## 3b. V4 on all six kernels (3B, PRELIMINARY)

`qwen2.5-coder:3b`, seeds 1/2/3, first try only (no repair), 0 API errors.

| ID | Kernel | Compiled | Correct | Avg gen time |
|---|---|---|---|---:|
| B01 | vector_add | 3/3 | 3/3 | 4.8 s |
| B02 | matrix_multiply | 3/3 | 3/3 (1 = no OpenMP, safe abstention) | 7.8 s |
| B03 | array_sum | 3/3 | 3/3 | 3.5 s |
| B04 | moving_average | 2/3 | 2/3 | 7.5 s |
| B05 | prefix_sum | 1/3 | 0/3 | 17.4 s |
| B06 | histogram | 2/3 | 2/3 | 6.0 s |
| Total | | 14/18 | 13/18 | |

- 4 compile failures are simple (undeclared variable in a data-sharing clause, unterminated comment): good repair cases for RQ2.
- Only compiled-but-wrong answer: prefix sum with `reduction(+:sum)` on a loop-carried chain. M1's test catches it at
  2/4/8 threads, not at 1 thread → **validation must use more than one thread**.
- Histogram answers used an array reduction instead of private copies (valid).
- M1's matrix test uses only a 3×3 matrix (weak; for M4).
- Full table: `generated/v4_all_kernels/summary.md`.

## 4. Known limitations

- 3-model comparison only on B03. All six kernels only with the 3B, first try only.
- 3 seeds per model: differences of one answer are 33 points; treat them as noise.
- The compile/correctness check in the comparison is a temporary M2 check with Member 1's test,
  not the M3/M4 pipeline.
- The 7B needs ~2.8 GB free RAM beyond the GPU. With less, Ollama fails to load it
  (`failed to allocate CUDA_Host buffer`). Close other programs before 7B runs.
- 7B timing depends on free RAM (it runs partly on the CPU). Load time is reported separately.
- `seconds` (wall time) is larger than `prompt_eval_s + gen_s` (about 2 s of Ollama overhead on the
  first request after a load). Use `gen_s` for generation time.
- Small models do not follow rule 6 (ANALYSIS comment position); this is only a warning.
- `llm.py` cannot detect syntax errors (e.g. the 1.5B stray `c` line). That is for the compiler.
- Seed-1 results were made with an earlier one-off script (same prompt and settings); see
  `generated/b03_model_comparison/seed1_smoke_20261216/NOTES.md`.

## 5. How Member 3 calls `generate()` and `repair()`

```python
from src import llm

src = open("benchmarks/sequential/array_sum.c", encoding="utf-8").read()

v4 = llm.generate("array_sum", src, 1, model="qwen2.5-coder:7b")        # attempt 1 = V4
if v4.ok:
    compile v4.files["c"]  (link with benchmarks/sequential/array_sum.c, -I benchmarks/sequential)
cand = v4
for attempt in (2, 3):                                                   # max 3 attempts in total
    if <cand compiled and validated>:
        break
    diagnostics = <GCC stderr, or Member 4's validator message, or cand.reason/warnings if not cand.ok>
    cand = llm.repair("array_sum", src, cand.code or "", diagnostics, attempt,
                      generation_id=cand.generation_id, model=cand.model, run_id=cand.run_id)
# if nothing passed after attempt 3: use the original sequential kernel (fallback)
```

Rules for Member 3:

- Always pass `generation_id`, `model` and `run_id` of the candidate being repaired. Then the repair
  is saved next to it and `parent` is set. (The agreed 5-argument call also works; it assumes
  `generation_id=1` and records a warning.)
- `repair(attempt=4)` returns `reason="max_attempts_exceeded"` and does not call the model.
- If `cand.ok` is False (for example `bad_signature`), do not compile it; count it as a failed attempt
  and pass `cand.reason` + `cand.warnings` as the diagnostics.
- A V4 compile failure stays a failed V4: write compile/validation results to your own file
  (suggested `attemptN.outcome.json` next to the attempt). Never edit M2's files.
- `api_error` / `timeout` are model failures, not code failures. Record them separately.

## 6. How to pass diagnostics to `repair()`

`diagnostics` is plain text. Send the useful part, not everything:

- Compiler: GCC's stderr (file:line:column: error ...). Keep the first errors; cut very long output.
- Validator: what failed and how, e.g. `wrong result at 4 threads: got 41.0, expected 99.0 (n=1000000)`,
  `crash (exit code -11) at 8 threads`, `timeout after 60 s`.
- LLM-side rejection: `cand.reason` and `cand.warnings`, e.g.
  `bad_signature: signature is 'double array_sum_omp(int n)', expected '...'`.

## 7. Files

**Owned by Member 2** (others should not edit without asking): `src/llm.py`, `src/__init__.py`,
`prompts/parallelize.txt`, `prompts/repair.txt`, the `llm` section of `config.json`,
`tests/test_llm.py`, `tests/test_llm_real.py`, `tests/fixtures/llm/`, `experiments/m2_b03_comparison.py`,
`generated/` (attempt files: never edit or overwrite), this report.

**Not modified by Member 2:** `benchmarks/` (Member 1), `tests/test_*.c` and `tests/benchmark_*.c`
(Member 1), `research/dependencies.md`, `research/literature_review.md`.
Shared: `config.json` (`feedback.max_attempts` is shared with Member 3), `requirements.txt`.

## 8. Reproduce

```bash
pip install -r requirements.txt
python -m pytest -v tests/test_llm.py                                  # fake Ollama, ~1 s
ollama pull qwen2.5-coder:1.5b qwen2.5-coder:3b qwen2.5-coder:7b       # one at a time
PARALLM_REAL_OLLAMA=1 python -m pytest -v tests/test_llm_real.py      # real model (1.5B)
python experiments/m2_b03_comparison.py --seeds 2 3                    # new generations (new run folder)
python experiments/m2_b03_comparison.py --summarize                    # rebuild the table
```

## 9. Optional larger model (not run)

`config.json → llm.optional_models` has a disabled `qwen2.5-coder:14b` entry with its own `host`
and `hardware`. To use it: run Ollama on Colab, set `host` to the tunnel URL, record the digest,
call `generate(..., model="qwen2.5-coder:14b")`. Each Candidate records `host` and `hardware`.
Do not put Colab timing in the same table as laptop timing without a hardware column.

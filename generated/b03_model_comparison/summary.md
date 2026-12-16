# B03 preliminary model comparison (PRELIMINARY: one kernel, 3 seeds)

| Model | Generation Time | Tokens/sec | Compilation | Correctness |
| ----- | --------------: | ---------: | ----------- | ----------- |
| 1.5B | 1.1 s | 76.6 | 2/3 pass | 2/3 pass (1 not tested) |
| 3.1B | 3.8 s | 45.9 | 3/3 pass | 3/3 pass |
| 7.6B ¹ | 31.6 s | 7.1 | 3/3 pass | 3/3 pass |

Averages over seeds that produced an answer. Generation time = Ollama eval_duration (model load time excluded). Correctness = Member 1's test_array_sum passes at 1, 2, 4 and 8 threads (M2 experiment check, not the M3/M4 pipeline). 'Not tested' = not compiled / not validated.
¹ includes 1 API failure (out of memory) that was retried once with the same settings; the failure is kept and listed below.

## Every attempt

| Model | Seed | Try | Generated | Gen time (s) | Tok/s | GPU/CPU | Compiled | Correct (1/2/4/8 thr) | Note |
| --- | ---: | ---: | --- | ---: | ---: | --- | --- | --- | --- |
| 1.5B | 1 | 1 | yes | 1.3 | 67.7 | 100% GPU | Fail | Not tested |  |
| 1.5B | 2 | 1 | yes | 1.028 | 83.66 | 100% GPU / 0% CPU | Pass | Pass |  |
| 1.5B | 3 | 1 | yes | 1.098 | 78.32 | 100% GPU / 0% CPU | Pass | Pass |  |
| 3.1B | 1 | 1 | yes | 4.03 | 39.0 | 100% GPU | Pass | Pass |  |
| 3.1B | 2 | 1 | yes | 3.245 | 49.31 | 100% GPU / 0% CPU | Pass | Pass |  |
| 3.1B | 3 | 1 | yes | 4.255 | 49.35 | 100% GPU / 0% CPU | Pass | Pass |  |
| 7.6B | 1 | 1 | no | — | — | n/a | Not tested | Not tested | api_error |
| 7.6B | 1 | 2 | yes | 30.56 | 7.2 | 58%/42% CPU/GPU | Pass | Pass |  |
| 7.6B | 2 | 1 | yes | 31.387 | 6.98 | 42% GPU / 58% CPU | Pass | Pass |  |
| 7.6B | 3 | 1 | yes | 32.972 | 7.01 | 42% GPU / 58% CPU | Pass | Pass |  |

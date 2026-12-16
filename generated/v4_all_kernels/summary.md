# V4 first answers, all kernels (PRELIMINARY: first try only, no repair)

Correctness = Member 1's test_<kernel> passes at 1, 2, 4 and 8 threads (temporary M2 check, not the M3/M4 pipeline). 'Not tested' = rejected by LLM checks or did not compile.


## qwen2.5-coder:3b — run `v4all-20261216-112018`

| ID | Kernel | LLM checks | Compiled | Correct | Avg gen time | Avg tok/s |
| --- | --- | --- | --- | --- | ---: | ---: |
| B01 | vector_add | 3/3 ok | 3/3 | 3/3 | 4.8 s | 48.4 |
| B02 | matrix_multiply | 3/3 ok | 3/3 | 3/3 | 7.8 s | 49.0 |
| B03 | array_sum | 3/3 ok | 3/3 | 3/3 | 3.5 s | 48.8 |
| B04 | moving_average | 3/3 ok | 2/3 | 2/3 (1 not tested) | 7.5 s | 49.0 |
| B05 | prefix_sum | 3/3 ok | 1/3 | 0/3 (2 not tested) | 17.4 s | 48.7 |
| B06 | histogram | 3/3 ok | 2/3 | 2/3 (1 not tested) | 6.0 s | 48.9 |

| ID | Seed | Try | LLM checks | Compiled | Correct | Gen (s) | GPU | OpenMP used | Problem |
| --- | ---: | ---: | --- | --- | --- | ---: | --- | --- | --- |
| B01 | 1 | 1 | ok | Pass | Pass | 4.227 | 100% | #pragma omp parallel for |  |
| B01 | 2 | 1 | ok | Pass | Pass | 4.499 | 100% | #pragma omp parallel for |  |
| B01 | 3 | 1 | ok | Pass | Pass | 5.788 | 100% | #pragma omp parallel for |  |
| B02 | 1 | 1 | ok | Pass | Pass | 6.534 | 100% | none (sequential) | no OpenMP: safe abstention (correct, no speedup) |
| B02 | 2 | 1 | ok | Pass | Pass | 7.274 | 100% | #pragma omp parallel for collapse(2) |  |
| B02 | 3 | 1 | ok | Pass | Pass | 9.723 | 100% | #pragma omp parallel for collapse(2) |  |
| B03 | 1 | 1 | ok | Pass | Pass | 3.233 | 100% | #pragma omp parallel for reduction(+:sum) |  |
| B03 | 2 | 1 | ok | Pass | Pass | 3.186 | 100% | #pragma omp parallel for reduction(+:sum) |  |
| B03 | 3 | 1 | ok | Pass | Pass | 4.105 | 100% | #pragma omp parallel for reduction(+:sum) |  |
| B04 | 1 | 1 | ok | Fail | Not tested | 8.611 | 100% | #pragma omp parallel for shared(output) private(sum)<br>#pragma omp parallel for reduction(+:sum) | attempt1.c:38:53: error: 'sum' undeclared (first use in this function) |
| B04 | 2 | 1 | ok | Pass | Pass | 7.579 | 100% | #pragma omp parallel for<br>#pragma omp parallel for reduction(+:sum) |  |
| B04 | 3 | 1 | ok | Pass | Pass | 6.183 | 100% | #pragma omp parallel for |  |
| B05 | 1 | 1 | ok | Fail | Not tested | 42.458 | 100% | none (sequential) | attempt1.c:13:5: error: unterminated comment |
| B05 | 2 | 1 | ok | Pass | Fail | 4.211 | 100% | #pragma omp parallel for reduction(+:sum) | 2 thr: FAIL (exit 1): FAILED: Normal prefix sum; 4 thr: FAIL (exit 1): FAILED: Normal prefix sum; 8 thr: FAIL (exit 1): FAILED: Normal prefix sum |
| B05 | 3 | 1 | ok | Fail | Not tested | 5.618 | 100% | #pragma omp parallel for shared(input, output) private(sum) | attempt1.c:21:60: error: 'sum' undeclared (first use in this function) |
| B06 | 1 | 1 | ok | Pass | Pass | 6.603 | 100% | #pragma omp parallel for reduction(+:histogram[:HISTOGRAM_BINS]) |  |
| B06 | 2 | 1 | ok | Pass | Pass | 5.439 | 100% | #pragma omp parallel for reduction(+:histogram[0:HISTOGRAM_BINS]) |  |
| B06 | 3 | 1 | ok | Fail | Not tested | 6.066 | 100% | #pragma omp parallel for shared(histogram) default(none) private(i) | attempt1.c:33:70: error: 'i' undeclared (first use in this function) |

# Loop dependencies and OpenMP decisions

This analysis refers to the sequential functions in `benchmarks/sequential/`.
The input/output contract and full-output tests still determine whether a
particular generated implementation is accepted.

| Kernel | Dependence | Safe parallel decision | Main hazard |
|---|---|---|---|
| `vector_add` | Iteration `i` reads `a[i]`, `b[i]` and writes only `c[i]`. | Split independent iterations with `omp parallel for`. | Input/output aliasing is not specified as a supported case; do not assume arbitrary alias safety. |
| `matrix_multiply` | Each `(i,j)` computes one `c[i*n+j]`; its `k` loop accumulates a local `sum`. | Parallelize outer `i` (or independent `(i,j)`) while keeping each element's reduction private. | Parallelizing `k` naively races on `sum`; memory locality limits speed. |
| `array_sum` | Every iteration updates the same scalar `sum`. | Use `reduction(+:sum)`; each worker accumulates locally and combines at the end. | Floating-point addition order changes with thread count, so validation uses a documented tolerance. |
| `moving_average` | Windows overlap in **reads** of `input`, but each iteration writes a distinct `output[i]`. | Parallelize outer `i`; make each window's `sum` private. | If input and output overlap in memory, the independence argument changes; supported tests use separate arrays. |
| `prefix_sum` | `output[i]` depends on every preceding input through the running `sum`. | Keep sequential unless implementing and validating a multi-stage scan. | A simple `parallel for` changes the result; all three recorded generated candidates failed validation. |
| `histogram` | Many input positions may increment the same `histogram[bin]`. | Use atomic increments or per-thread private bins followed by a merge. | Unsynchronized increments lose counts; atomics can contend heavily on skewed inputs. |

For all kernels, OpenMP variables should have the intended sharing scope, and
parallel code must match the sequential output contract at tested sizes and
thread counts. A safe sequential abstention is correct behavior but does not
count as parallel speedup. These choices follow the dependence principles in
Samuel P. Midkiff, *Automatic Parallelization* (2012), supplied with the course.

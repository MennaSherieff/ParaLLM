# Local GCC rerun, 25 December 2026

This is a **new, complete medium-size-only** rerun of the recorded candidate
manifest on one WSL2 host. It is separate from the original four-logical-CPU
result set in `results/`. See `environment.json` for the exact machine and
compiler. All six kernels used seed 42, five timed repetitions, and 1/2/4/8
OpenMP threads. Generation occurred previously on another host and is not part
of the measured kernel runtime.

The full project test suite on this machine reported 123 passed, 3 skipped.
The CSV contains 136 summary rows and 686 raw rows. Six V4 first-attempt
failure rows have no timing value, as expected from the candidate manifest;
accepted candidates had no failed timed measurements in this rerun. The 18
V5 selected rows comprise 11 labeled parallel speedups, two safe abstentions,
and five sequential fallbacks. These labels are per generation, not six
independent benchmark programs.

These results do **not** cover small or large sizes and are not sufficient by
themselves for the final paper's complete performance claims. Rerun any
additional sizes on this same host and keep them separate from the original
four-logical-CPU measurements. In particular, matrix multiplication at
dimension 1024 needs a longer dedicated run.

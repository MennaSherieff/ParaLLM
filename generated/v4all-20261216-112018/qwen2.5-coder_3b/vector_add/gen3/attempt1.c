/* ANALYSIS: 
   - The kernel vector_add_seq contains a single loop that iterates over the range [0, n-1].
   - Each iteration of the loop reads from the input arrays a and b and writes to the output array c.
   - There are no loop-carried dependencies, as each iteration depends only on the current iteration's inputs.
   - The loop does not access or modify the same memory location, so there are no shared variables.
   - The loop does not have any potential data races, as it does not access or modify memory locations concurrently.
   - The loop can be safely executed in parallel, as it does not depend on the results of previous iterations.
   - The overhead of parallelization is not justified for the amount of work, as the loop is already efficient.
   - Therefore, the loop is parallelized using OpenMP's parallel for directive.
*/

#include "../common/vector_add.h"
#include <omp.h>

void vector_add_omp(
    const double *a,
    const double *b,
    double *c,
    size_t n
) {
    if (n == 0) return; // Handle empty input

    #pragma omp parallel for
    for (size_t i = 0; i < n; i++) {
        c[i] = a[i] + b[i];
    }
}

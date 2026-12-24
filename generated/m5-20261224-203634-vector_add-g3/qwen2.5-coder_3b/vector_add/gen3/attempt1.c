/* ANALYSIS:
   - The kernel vector_add_seq iterates over an array of size n and performs a simple addition operation.
   - There are no loop-carried dependencies or shared variables that would prevent parallel execution.
   - The kernel does not modify any shared memory locations, so no synchronization is needed.
   - The kernel does not access or modify the same memory location multiple times, so pointer aliasing is not a concern.
   - The kernel does not call any functions that have side effects, so function calls do not affect parallel execution.
   - The kernel does not read or write files, print output, or call system(), exec(), or network functions.
   - The kernel does not modify any function parameters or remove existing functionality.
   - The kernel is already sequential and does not require any parallelization.
   - The overhead of parallelization is not justified for the amount of work.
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

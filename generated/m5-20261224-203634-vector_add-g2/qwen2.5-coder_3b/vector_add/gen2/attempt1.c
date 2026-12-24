/* ANALYSIS: 
   - The kernel vector_add_seq iterates over an array of size n and performs a simple addition operation.
   - There are no loop-carried dependencies, as each iteration of the loop does not depend on any previous iterations.
   - The loop accesses and modifies the same memory location c[i] in each iteration, which is a shared variable.
   - The loop does not have any potential data races, as it only accesses and modifies the same memory location.
   - The loop can be safely executed in parallel, as each iteration does not depend on any previous iterations and does not modify the same memory location.
   - The overhead of parallelization is justified for the amount of work, as the loop is simple and does not involve complex computations.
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

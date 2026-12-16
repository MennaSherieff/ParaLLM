/* ANALYSIS:
   - The kernel performs a simple element-wise addition of two arrays.
   - There are no loop-carried dependencies as each iteration only depends on its own input values.
   - The array 'c' is the only shared variable, and it is written to by each iteration.
   - The function does not modify the input arrays 'a' and 'b'.
   - The function is already sequential and does not have any parallelizable loops.
   - Parallelization would not improve performance due to the lack of dependencies and the small size of the operations.
*/

#include "../common/vector_add.h"
#include <omp.h>

void vector_add_omp(
    const double *a,
    const double *b,
    double *c,
    size_t n
) {
    if (c == NULL) {
        return;
    }

    #pragma omp parallel for
    for (size_t i = 0; i < n; i++) {
        c[i] = a[i] + b[i];
    }
}

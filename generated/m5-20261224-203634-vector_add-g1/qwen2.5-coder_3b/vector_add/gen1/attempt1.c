#include "../common/vector_add.h"
#include <omp.h>

void vector_add_omp(
    const double *a,
    const double *b,
    double *c,
    size_t n
) {
    /* ANALYSIS:
     * The kernel performs a simple element-wise addition of two arrays.
     * There are no loop-carried dependencies, as each iteration of the loop
     * only depends on the previous iteration's result. The only shared variable
     * is the output array c, which is written to by each iteration.
     * The loop can be safely parallelized because each iteration does not depend
     * on the results of other iterations. The overhead of parallelization
     * is justified for the amount of work, as the loop is not trivially
     * parallelizable.
     */

    #pragma omp parallel for
    for (size_t i = 0; i < n; i++) {
        c[i] = a[i] + b[i];
    }
}

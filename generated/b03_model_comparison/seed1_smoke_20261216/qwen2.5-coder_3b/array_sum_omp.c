#include "../common/array_sum.h"
#include <omp.h>

double array_sum_omp(
    const double *input,
    size_t n
) {
    double sum = 0.0;

    /* ANALYSIS: 
     * - The loop has a single dependency: the sum is updated in each iteration.
     * - The loop does not access or modify the same memory location in parallel.
     * - The loop can be safely executed in parallel.
     * - The overhead of parallelization is justified for the amount of work.
     */

    #pragma omp parallel for reduction(+:sum)
    for (size_t i = 0; i < n; i++) {
        sum += input[i];
    }

    return sum;
}

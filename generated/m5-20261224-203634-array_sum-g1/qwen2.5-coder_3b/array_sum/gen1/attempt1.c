#include "../common/array_sum.h"
#include <omp.h>

double array_sum_omp(
    const double *input,
    size_t n
) {
    double sum = 0.0;

    /* ANALYSIS: 
     * - The loop iterates over the input array and computes the sum of its elements.
     * - There are no loop-carried dependencies as each iteration only depends on the previous iteration's result.
     * - The loop does not access or modify the same memory location in parallel, so it can be safely parallelized.
     * - The loop is not parallelized because it is not possible to parallelize the addition operation without introducing data races.
     * - The overhead of parallelization is not justified for the amount of work.
     */

    #pragma omp parallel for reduction(+:sum)
    for (size_t i = 0; i < n; i++) {
        sum += input[i];
    }

    return sum;
}

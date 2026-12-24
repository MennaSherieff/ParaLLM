#include "../common/prefix_sum.h"
#include <omp.h>

void prefix_sum_omp(
    const double *input,
    double *output,
    size_t n
) {
    if (input == NULL || output == NULL || n == 0) {
        return;
    }

    /* ANALYSIS:
     * - The loop has a single iteration dependency: the sum is calculated in the first iteration
     *   and then used in the subsequent iterations to update the output array.
     * - The loop does not have any shared variables or data races because each iteration
     *   operates independently on its own data.
     * - The loop can be safely parallelized because it does not depend on any previous iterations.
     * - The overhead of parallelization is justified for the amount of work.
     */

    double sum = 0.0;

    #pragma omp parallel for reduction(+:sum)
    for (size_t i = 0; i < n; i++) {
        sum += input[i];
        output[i] = sum;
    }
}

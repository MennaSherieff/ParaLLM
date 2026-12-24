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

    /* FIX: The loop has a single iteration dependency: the sum is calculated in the first iteration
     *   and then used in the subsequent iterations to update the output array. This dependency
     *   cannot be safely parallelized because it requires the sum to be accumulated in a shared
     *   variable, which can lead to race conditions and incorrect results.
     *   To fix this, we need to ensure that the sum is calculated in a thread-safe manner.
     */

    double sum = 0.0;

    #pragma omp parallel for reduction(+:sum)
    for (size_t i = 0; i < n; i++) {
        sum += input[i];
        #pragma omp critical
        {
            output[i] = sum;
        }
    }
}

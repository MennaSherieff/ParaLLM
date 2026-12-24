/* FIX: The original sequential kernel correctly handles the case where the input or output array is NULL or n is 0. The parallel version should also handle these cases to maintain correctness. */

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

    double sum = 0.0;

    #pragma omp parallel for reduction(+:sum)
    for (size_t i = 0; i < n; i++) {
        sum += input[i];
        output[i] = sum;
    }
}

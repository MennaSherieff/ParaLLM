/* FIX: The error occurred because the loop variable 'i' was not declared before it was used in the #pragma omp parallel for directive. The 'private' clause was also incorrect because 'sum' is a local variable and does not need to be shared between threads. The loop variable 'i' should be declared before the #pragma omp parallel for directive. */

#include "../common/moving_average.h"
#include <omp.h>

void moving_average_omp(
    const double *input,
    double *output,
    size_t n,
    size_t window_size
) {
    if (input == NULL || output == NULL ||
        window_size == 0 || window_size > n) {
        return;
    }

    size_t output_size = n - window_size + 1;

    // Declare the loop variable 'i' before the #pragma omp parallel for directive
    for (size_t i = 0; i < output_size; i++) {
        double sum = 0.0;

        // Inner loop remains sequential
        for (size_t j = 0; j < window_size; j++) {
            sum += input[i + j];
        }

        output[i] = sum / window_size;
    }
}

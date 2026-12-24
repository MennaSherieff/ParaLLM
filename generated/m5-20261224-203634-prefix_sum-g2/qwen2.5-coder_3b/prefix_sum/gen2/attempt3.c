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

    /* FIX: The error was due to the fact that the variable 'sum' was not declared before it was used in the parallel loop. To fix this, we declare 'sum' before the loop. */

    double sum = 0.0;

    #pragma omp parallel for reduction(+:sum)
    for (size_t i = 0; i < n; i++) {
        sum += input[i];
        output[i] = sum;
    }
}

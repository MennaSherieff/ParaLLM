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
     * The kernel performs a simple prefix sum operation, where each element in the output array is the sum of all elements up to that index in the input array.
     * The loop-carried dependency is between the sum calculation and the output assignment, which means that the sum must be computed before the output is written.
     * There are no shared variables, and the operations are independent for each iteration.
     * The loop can be safely parallelized, as each iteration does not depend on the results of other iterations.
     * The overhead of parallelization is justified for the amount of work, as the loop is not trivially parallelizable.
     */

    #pragma omp parallel for shared(input, output) private(sum)
    for (size_t i = 0; i < n; i++) {
        sum = 0.0;
        for (size_t j = 0; j <= i; j++) {
            sum += input[j];
        }
        output[i] = sum;
    }
}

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

    /* ANALYSIS: 
     * The kernel computes the moving average of an input array. Each output element is the average of a window of consecutive elements in the input array.
     * The loop-carried dependency is between the inner loop (summing the window) and the outer loop (writing to the output).
     * The shared variable is the sum, which is updated in each iteration of the inner loop.
     * The outer loop can be parallelized because each iteration of the outer loop writes to a different output element and does not depend on the results of previous iterations.
     * The inner loop cannot be parallelized because it depends on the sum computed in the previous iteration.
     * The overhead of parallelization is justified because the computation of the moving average is parallelizable and the input size is large enough to benefit from parallel execution.
     */

    #pragma omp parallel for shared(output) private(sum)
    for (size_t i = 0; i < output_size; i++) {
        double sum = 0.0;

        for (size_t j = 0; j < window_size; j++) {
            sum += input[i + j];
        }

        output[i] = sum / window_size;
    }
}

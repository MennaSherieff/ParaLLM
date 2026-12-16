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
     * The kernel computes the moving average of an input array. Each output element
     * is the average of a window of consecutive elements in the input array.
     * 
     * Dependencies:
     * - The inner loop (j) depends on the outer loop (i) because the sum of the
     *   window is calculated for each output element.
     * - The inner loop (j) also depends on the previous iteration of the outer loop
     *   (i) because the sum is updated in place.
     * 
     * Parallelization decisions:
     * - The inner loop (j) can be parallelized because it does not depend on the
     *   previous iterations of the outer loop (i) and does not modify shared data.
     * - The outer loop (i) cannot be parallelized because it depends on the inner loop
     *   (j) and modifies shared data (output[i]).
     * 
     * The overhead of parallelization is justified because the inner loop is
     * computationally intensive and the window size is typically small compared to the
     * input size.
     */

    #pragma omp parallel for shared(output) private(sum)
    for (size_t i = 0; i < output_size; i++) {
        double sum = 0.0;

        #pragma omp parallel for reduction(+:sum)
        for (size_t j = 0; j < window_size; j++) {
            sum += input[i + j];
        }

        output[i] = sum / window_size;
    }
}

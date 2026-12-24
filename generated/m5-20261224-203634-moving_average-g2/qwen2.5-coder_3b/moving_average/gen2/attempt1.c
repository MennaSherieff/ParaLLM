/* ANALYSIS:
   - The kernel computes the moving average of an input array over a specified window size.
   - The outer loop iterates over the output array, and the inner loop calculates the sum of the window elements.
   - The sum is then divided by the window size to compute the average.
   - The outer loop has a dependency on the inner loop, as each output element depends on the sum of the current window.
   - The inner loop has no dependencies between iterations, as it only reads and writes to the current index.
   - The outer loop can be parallelized because it does not depend on the results of previous iterations.
   - The inner loop cannot be parallelized because it depends on the results of the outer loop.
   - The kernel is already sequential, as it does not have any parallelizable loops.
*/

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

    // Parallelize the outer loop
    #pragma omp parallel for shared(output) private(i, sum)
    for (size_t i = 0; i < output_size; i++) {
        double sum = 0.0;

        // Inner loop remains sequential
        for (size_t j = 0; j < window_size; j++) {
            sum += input[i + j];
        }

        output[i] = sum / window_size;
    }
}

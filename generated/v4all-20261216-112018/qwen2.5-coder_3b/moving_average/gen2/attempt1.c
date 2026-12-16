/* ANALYSIS:
   - The kernel `moving_average_seq` calculates the moving average of an input array.
   - It has a nested loop where each iteration reads from the input array and writes to the output array.
   - The inner loop (j) depends on the outer loop (i) because it calculates the sum of a window of elements.
   - There are no shared variables between iterations of the inner loop, but the outer loop writes to the output array.
   - The inner loop accesses the same memory location multiple times, which can lead to data races if not properly synchronized.
   - The kernel is not parallelizable due to the nested loop structure and the need to access the same memory location multiple times.
   - The overhead of parallelization is not justified for the amount of work, as the sequential implementation is already efficient.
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

    // Use OpenMP to parallelize the outer loop
    #pragma omp parallel for
    for (size_t i = 0; i < output_size; i++) {
        double sum = 0.0;

        // Use OpenMP to parallelize the inner loop
        #pragma omp parallel for reduction(+:sum)
        for (size_t j = 0; j < window_size; j++) {
            sum += input[i + j];
        }

        output[i] = sum / window_size;
    }
}

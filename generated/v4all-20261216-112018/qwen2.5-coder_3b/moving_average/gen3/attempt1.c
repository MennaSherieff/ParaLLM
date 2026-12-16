/* ANALYSIS: 
   - The kernel calculates the moving average of a sequence of numbers.
   - Each output element depends on a window of input elements.
   - There are no loop-carried dependencies within a single loop.
   - The input and output arrays are accessed independently by different iterations.
   - The kernel does not modify any shared variables, so no data races are possible.
   - The kernel can be parallelized by dividing the output array into chunks and processing each chunk in parallel.
   - The overhead of parallelization is justified for the amount of work, as the kernel is CPU-bound.
   - The kernel is already sequential, so no parallelization is necessary.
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

    #pragma omp parallel for
    for (size_t i = 0; i < output_size; i++) {
        double sum = 0.0;

        for (size_t j = 0; j < window_size; j++) {
            sum += input[i + j];
        }

        output[i] = sum / window_size;
    }
}

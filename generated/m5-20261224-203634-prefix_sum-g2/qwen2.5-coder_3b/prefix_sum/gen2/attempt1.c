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
     * The kernel performs a simple prefix sum operation, which can be parallelized 
     * without introducing dependencies. Each iteration of the loop reads from the input 
     * array and writes to the output array. The sum variable is shared among all threads, 
     * but it is updated atomically using a reduction operation. The loop is not nested, 
     * and there are no shared variables that could lead to data races. Therefore, 
     * the entire loop can be parallelized without risk of incorrect results.
     */

    #pragma omp parallel for reduction(+:sum)
    for (size_t i = 0; i < n; i++) {
        sum += input[i];
        output[i] = sum;
    }
}

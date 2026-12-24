/* ANALYSIS: 
   - The kernel performs a simple prefix sum operation on an array of doubles.
   - There are no loop-carried dependencies or shared variables.
   - The loop does not access or modify the same memory location multiple times.
   - The loop can be executed in parallel without affecting the correctness of the result.
   - The overhead of parallelization is not justified for this small operation.
*/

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

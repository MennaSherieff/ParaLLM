/* ANALYSIS: 
   - The kernel performs a simple prefix sum operation, which is a linear scan of the input array.
   - There are no loop-carried dependencies or shared variables that require synchronization.
   - The loop can be executed in parallel without affecting the correctness of the result.
   - The overhead of parallelization is minimal for this operation, so parallel execution is justified.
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

    // Use OpenMP to parallelize the loop
    #pragma omp parallel for reduction(+:sum)
    for (size_t i = 0; i < n; i++) {
        sum += input[i];
        output[i] = sum;
    }
}

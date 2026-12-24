/* ANALYSIS: 
   - The kernel iterates over an array of doubles and accumulates their sum.
   - There are no loop-carried dependencies or shared variables that would prevent parallel execution.
   - The loop is simple and does not involve complex operations or function calls that could introduce side effects.
   - The loop can be safely parallelized without affecting the correctness of the sum calculation.
   - The overhead of parallelization is minimal given the simplicity of the loop.
*/

#include "../common/array_sum.h"
#include <omp.h>

double array_sum_omp(
    const double *input,
    size_t n
) {
    double sum = 0.0;

    #pragma omp parallel for reduction(+:sum)
    for (size_t i = 0; i < n; i++) {
        sum += input[i];
    }

    return sum;
}

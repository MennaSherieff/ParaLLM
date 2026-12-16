/* ANALYSIS: 
   - The kernel iterates over the input array and calculates the sum of its elements.
   - There are no loop-carried dependencies or shared variables that would prevent parallel execution.
   - The loop can be safely executed in parallel without data races or side effects.
   - The overhead of parallelization is justified for the amount of work.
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

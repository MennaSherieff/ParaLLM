/* ANALYSIS:
   - The kernel `array_sum_seq` calculates the sum of an array of doubles.
   - The loop iterates over each element of the array and adds it to the sum.
   - There are no loop-carried dependencies or shared variables that would prevent parallel execution.
   - The loop can be safely parallelized without affecting the correctness of the result.
   - The overhead of parallelization is justified for the amount of work, as the loop is computationally intensive.
   - The loop is not parallelized because it does not have any dependencies or shared variables that would prevent parallel execution.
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

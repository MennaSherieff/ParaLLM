/* ANALYSIS:
   - The function array_sum_seq iterates over an array of doubles and calculates the sum of its elements.
   - There are no nested loops or complex dependencies within the loop.
   - The loop does not access or modify the same memory location multiple times.
   - There are no shared variables or potential data races.
   - The loop can be safely executed in parallel without affecting the result.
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

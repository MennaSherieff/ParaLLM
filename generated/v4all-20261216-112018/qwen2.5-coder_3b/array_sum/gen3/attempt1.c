/* ANALYSIS:
   - The kernel `array_sum_seq` calculates the sum of an array of doubles.
   - The loop iterates over each element of the input array and adds it to the sum.
   - There are no loop-carried dependencies or shared variables in this loop.
   - The loop can be safely parallelized because it does not depend on any previous iterations.
   - The overhead of parallelization is justified for the amount of work, as the loop is simple and the size of the input array is likely to be large.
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

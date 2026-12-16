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

/* ANALYSIS: 
   - The loop is a simple reduction operation where each iteration adds an element of the input array to the sum.
   - There are no loop-carried dependencies, as each iteration does not depend on the result of any other iteration.
   - The variable 'sum' is shared among all threads, but it is safely modified using the reduction clause.
   - The selected parallelization strategy is to use the 'parallel for' construct with a reduction clause to ensure that the sum is correctly computed in parallel.
   - The overhead of parallelization is justified for the amount of work, as the loop is a simple and parallelizable operation. */

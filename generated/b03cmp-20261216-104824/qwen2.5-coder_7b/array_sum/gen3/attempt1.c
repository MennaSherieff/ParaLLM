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
   - The loop is a simple reduction where each iteration adds an element of the input array to the sum.
   - There are no loop-carried dependencies, as each iteration only depends on the current value of input[i] and the current value of sum.
   - The variable sum is shared among all threads, but it is safely modified using the reduction clause, which ensures that the final sum is the correct sum of all elements in the array.
   - The overhead of parallelization is justified for the amount of work, as the loop is simple and can be easily parallelized.
   - The original behavior of the function is preserved, and the function is correctly parallelized using OpenMP. */

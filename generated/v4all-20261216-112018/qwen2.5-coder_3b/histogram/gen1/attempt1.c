/* ANALYSIS: 
   - The kernel iterates over the input array and updates the histogram array.
   - There are no loop-carried dependencies as each iteration of the outer loop does not depend on the previous iteration.
   - The histogram array is shared between iterations, but it is not modified by any other iteration.
   - The input array is also shared, but it is not modified by any other iteration.
   - The kernel does not modify any global variables or call any functions that could have side effects.
   - The kernel does not access or modify the same memory location from multiple iterations.
   - The kernel does not have any pointer aliasing issues.
   - The kernel can be parallelized without affecting its correctness.
   - The overhead of parallelization is justified for the amount of work.
*/

#include "../common/histogram.h"
#include <omp.h>

void histogram_omp(
    const unsigned char *input,
    size_t *histogram,
    size_t n
) {
    if (histogram == NULL) {
        return;
    }

    /* Initialize histogram */
    for (size_t i = 0; i < HISTOGRAM_BINS; i++) {
        histogram[i] = 0;
    }

    if (input == NULL) {
        return;
    }

    /* Count occurrences in parallel */
    #pragma omp parallel for reduction(+:histogram[:HISTOGRAM_BINS])
    for (size_t i = 0; i < n; i++) {
        histogram[input[i]]++;
    }
}

/* ANALYSIS: 
   - The kernel iterates over the input array and increments the corresponding bin in the histogram array.
   - There are no loop-carried dependencies or shared variables that would make parallel execution unsafe.
   - The kernel does not modify any shared memory locations, so no synchronization is necessary.
   - The kernel can be parallelized by splitting the input array into chunks and processing each chunk in parallel.
   - The overhead of parallelization is justified for the amount of work, as the kernel is CPU-bound.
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
    #pragma omp parallel for reduction(+:histogram[0:HISTOGRAM_BINS])
    for (size_t i = 0; i < n; i++) {
        histogram[input[i]]++;
    }
}

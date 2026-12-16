/* ANALYSIS: 
   - The kernel iterates over the input array and updates the histogram array.
   - Each iteration of the outer loop depends on the previous iteration, as it modifies the histogram array.
   - The inner loop also depends on the outer loop, as it reads the input array.
   - There are no shared variables or data races, as each iteration accesses and modifies its own data.
   - The kernel can be parallelized by distributing the outer loop iterations across multiple threads.
   - The inner loop cannot be parallelized because it depends on the previous iteration.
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
    #pragma omp parallel for shared(histogram) default(none) private(i)
    for (size_t i = 0; i < n; i++) {
        histogram[input[i]]++;
    }
}

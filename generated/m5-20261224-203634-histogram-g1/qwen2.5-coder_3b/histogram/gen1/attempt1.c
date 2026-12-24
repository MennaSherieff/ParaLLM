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

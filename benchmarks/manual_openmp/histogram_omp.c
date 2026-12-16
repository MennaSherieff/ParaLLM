
#include "../common/histogram.h"

#include <stdlib.h>
#include <stdint.h>
#include <omp.h>

void histogram_omp(
    const unsigned char *input,
    size_t *histogram,
    size_t n
) {
    if (histogram == NULL) {
        return;
    }

    /* Initialize final histogram */
    for (size_t i = 0; i < HISTOGRAM_BINS; i++) {
        histogram[i] = 0;
    }

    if (input == NULL || n == 0) {
        return;
    }

    int max_threads = omp_get_max_threads();

    /* Check allocation size for overflow */
    if ((size_t)max_threads >
        SIZE_MAX / (HISTOGRAM_BINS * sizeof(size_t))) {
        histogram_seq(input, histogram, n);
        return;
    }

    /* Allocate one private histogram per thread */
    size_t *local_histograms = calloc(
        (size_t)max_threads * HISTOGRAM_BINS,
        sizeof(size_t)
    );

    if (local_histograms == NULL) {
        histogram_seq(input, histogram, n);
        return;
    }

    #pragma omp parallel default(none) \
        shared(input, histogram, n, local_histograms)
    {
        int tid = omp_get_thread_num();

        size_t *local =
            local_histograms + (size_t)tid * HISTOGRAM_BINS;

        /* Stage 1: Build local histogram */
        #pragma omp for
        for (size_t i = 0; i < n; i++) {
            local[input[i]]++;
        }

        /* Stage 2: Merge local histograms */
        #pragma omp for schedule(static)
        for (size_t bin = 0; bin < HISTOGRAM_BINS; bin++) {

            size_t total = 0;

            for (int t = 0; t < omp_get_num_threads(); t++) {
                total += local_histograms[
                    (size_t)t * HISTOGRAM_BINS + bin
                ];
            }

            histogram[bin] = total;
        }
    }

    free(local_histograms);
}

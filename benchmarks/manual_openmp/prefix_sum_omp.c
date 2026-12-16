
#include "../common/prefix_sum.h"

#include <stdlib.h>
#include <omp.h>

void prefix_sum_omp(
    const double *input,
    double *output,
    size_t n
) {
    if (input == NULL || output == NULL || n == 0) {
        return;
    }

    int max_threads = omp_get_max_threads();

    double *partial_sums = calloc(
        max_threads, sizeof(double)
    );

    double *offsets = calloc(
        max_threads, sizeof(double)
    );

    if (partial_sums == NULL || offsets == NULL) {
        free(partial_sums);
        free(offsets);
        return;
    }

    #pragma omp parallel default(none) \
        shared(input, output, n, partial_sums, offsets)
    {
        int tid = omp_get_thread_num();
        int num_threads = omp_get_num_threads();

        size_t start = (n * tid) / num_threads;
        size_t end = (n * (tid + 1)) / num_threads;

        /* Stage 1: Local prefix sum */
        double sum = 0.0;

        for (size_t i = start; i < end; i++) {
            sum += input[i];
            output[i] = sum;
        }

        partial_sums[tid] = sum;

        #pragma omp barrier

        /* Stage 2: Calculate thread offsets */
        #pragma omp single
        {
            double running_sum = 0.0;

            for (int t = 0; t < num_threads; t++) {
                offsets[t] = running_sum;
                running_sum += partial_sums[t];
            }
        }

        #pragma omp barrier

        /* Stage 3: Apply offsets */
        double offset = offsets[tid];

        for (size_t i = start; i < end; i++) {
            output[i] += offset;
        }
    }

    free(partial_sums);
    free(offsets);
}

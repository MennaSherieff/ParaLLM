
#define _POSIX_C_SOURCE 200809L

#include <stdio.h>
#include <stdlib.h>
#include <stddef.h>
#include <time.h>
#include <omp.h>

#include "../benchmarks/common/histogram.h"

#define WARMUP 3
#define REPETITIONS 21

typedef void (*histogram_function)(
    const unsigned char *,
    size_t *,
    size_t
);

volatile size_t benchmark_sink = 0;

/* Return elapsed time in milliseconds */
double get_time_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);

    return ts.tv_sec * 1000.0 +
           ts.tv_nsec / 1000000.0;
}

/* Compare two histograms */
int results_match(
    const size_t *a,
    const size_t *b
) {
    for (size_t i = 0; i < HISTOGRAM_BINS; i++) {
        if (a[i] != b[i]) {
            return 0;
        }
    }

    return 1;
}

/* Calculate median */
int compare_doubles(const void *a, const void *b) {
    double x = *(const double *)a;
    double y = *(const double *)b;

    return (x > y) - (x < y);
}

double median(double *times, int n) {
    qsort(times, n, sizeof(double), compare_doubles);

    return times[n / 2];
}

/* Calculate checksum outside timed region */
size_t checksum(const size_t *histogram) {
    size_t sum = 0;

    for (size_t i = 0; i < HISTOGRAM_BINS; i++) {
        sum += histogram[i] * (i + 1);
    }

    return sum;
}

/* Benchmark a histogram implementation */
double benchmark_function(
    histogram_function function,
    const unsigned char *input,
    size_t *histogram,
    size_t n
) {
    double times[REPETITIONS];

    /* Warm-up */
    for (int i = 0; i < WARMUP; i++) {
        function(input, histogram, n);
        benchmark_sink = checksum(histogram);
    }

    /* Measured repetitions */
    for (int i = 0; i < REPETITIONS; i++) {

        double start = get_time_ms();

        function(input, histogram, n);

        double end = get_time_ms();

        times[i] = end - start;

        benchmark_sink = checksum(histogram);
    }

    return median(times, REPETITIONS);
}

int main(void) {

    const size_t sizes[] = {
        10000,
        1000000,
        10000000
    };

    const int thread_counts[] = {1, 2, 4, 8};

    const int num_sizes =
        sizeof(sizes) / sizeof(sizes[0]);

    const int num_thread_counts =
        sizeof(thread_counts) / sizeof(thread_counts[0]);

    omp_set_dynamic(0);

    printf("========================================\n");
    printf("          HISTOGRAM BENCHMARK           \n");
    printf("========================================\n");

    printf("Histogram bins: %d\n", HISTOGRAM_BINS);
    printf("Warm-up iterations: %d\n", WARMUP);
    printf("Measured repetitions: %d\n", REPETITIONS);

    for (int s = 0; s < num_sizes; s++) {

        size_t n = sizes[s];

        unsigned char *input =
            malloc(n * sizeof(unsigned char));

        size_t *seq_hist =
            malloc(HISTOGRAM_BINS * sizeof(size_t));

        size_t *omp_hist =
            malloc(HISTOGRAM_BINS * sizeof(size_t));

        if (!input || !seq_hist || !omp_hist) {
            printf("Memory allocation failed for N=%zu\n", n);

            free(input);
            free(seq_hist);
            free(omp_hist);

            return EXIT_FAILURE;
        }

        /* Initialize deterministic input */
        for (size_t i = 0; i < n; i++) {
            input[i] = (unsigned char)(i % HISTOGRAM_BINS);
        }

        printf("\n----------------------------------------\n");
        printf("Array size: %zu\n", n);
        printf("----------------------------------------\n");

        /* Sequential benchmark */
        double seq_time = benchmark_function(
            histogram_seq,
            input,
            seq_hist,
            n
        );

        printf("Sequential checksum: %zu\n",
               checksum(seq_hist));

        printf("Sequential time: %.3f ms\n\n", seq_time);

        printf("%-10s %-15s %-15s %-15s\n",
               "Threads",
               "Time (ms)",
               "Speedup",
               "Efficiency");

        for (int t = 0; t < num_thread_counts; t++) {

            int threads = thread_counts[t];

            omp_set_num_threads(threads);

            /* Validate before benchmarking */
            histogram_omp(input, omp_hist, n);

            if (!results_match(seq_hist, omp_hist)) {
                printf("Validation FAILED with %d threads!\n",
                       threads);

                free(input);
                free(seq_hist);
                free(omp_hist);

                return EXIT_FAILURE;
            }

            double omp_time = benchmark_function(
                histogram_omp,
                input,
                omp_hist,
                n
            );

            double speedup = seq_time / omp_time;
            double efficiency = speedup / threads * 100.0;

            printf("%-10d %-15.3f %-15.2f %-14.2f%%\n",
                   threads,
                   omp_time,
                   speedup,
                   efficiency);
        }

        printf("\nFull result validation: PASSED\n");

        free(input);
        free(seq_hist);
        free(omp_hist);
    }

    printf("\n========================================\n");
    printf("       BENCHMARK COMPLETED              \n");
    printf("========================================\n");

    return EXIT_SUCCESS;
}

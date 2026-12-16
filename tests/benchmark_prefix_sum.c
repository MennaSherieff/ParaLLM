
#define _POSIX_C_SOURCE 200809L

#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <stddef.h>
#include <time.h>
#include <omp.h>

#include "../benchmarks/common/prefix_sum.h"

#define WARMUP 3
#define REPETITIONS 21
#define TOLERANCE 1e-8

typedef void (*prefix_sum_function)(
    const double *, double *, size_t
);

volatile double benchmark_sink = 0.0;

/* Return elapsed time in milliseconds */
double get_time_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);

    return ts.tv_sec * 1000.0 +
           ts.tv_nsec / 1000000.0;
}

/* Compare two output arrays */
int results_match(
    const double *a,
    const double *b,
    size_t n
) {
    for (size_t i = 0; i < n; i++) {
        double scale = fmax(1.0, fmax(fabs(a[i]), fabs(b[i])));

        if (fabs(a[i] - b[i]) > TOLERANCE * scale) {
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
double checksum(const double *output, size_t n) {
    double sum = 0.0;

    for (size_t i = 0; i < n; i++) {
        sum += output[i];
    }

    return sum;
}

/* Benchmark a prefix sum implementation */
double benchmark_function(
    prefix_sum_function function,
    const double *input,
    double *output,
    size_t n
) {
    double times[REPETITIONS];

    /* Warm-up */
    for (int i = 0; i < WARMUP; i++) {
        function(input, output, n);
        benchmark_sink = checksum(output, n);
    }

    /* Measured repetitions */
    for (int i = 0; i < REPETITIONS; i++) {
        double start = get_time_ms();

        function(input, output, n);

        double end = get_time_ms();

        times[i] = end - start;

        benchmark_sink = checksum(output, n);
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

    const int num_sizes = sizeof(sizes) / sizeof(sizes[0]);

    const int num_thread_counts =
        sizeof(thread_counts) / sizeof(thread_counts[0]);

    omp_set_dynamic(0);

    printf("========================================\n");
    printf("         PREFIX SUM BENCHMARK           \n");
    printf("========================================\n");

    printf("Warm-up iterations: %d\n", WARMUP);
    printf("Measured repetitions: %d\n", REPETITIONS);

    for (int s = 0; s < num_sizes; s++) {

        size_t n = sizes[s];

        double *input = malloc(n * sizeof(double));
        double *seq_output = malloc(n * sizeof(double));
        double *omp_output = malloc(n * sizeof(double));

        if (!input || !seq_output || !omp_output) {
            printf("Memory allocation failed for N=%zu\n", n);

            free(input);
            free(seq_output);
            free(omp_output);

            return EXIT_FAILURE;
        }

        /* Initialize deterministic input */
        for (size_t i = 0; i < n; i++) {
            input[i] = (double)(i % 100) - 50.0;
        }

        printf("\n----------------------------------------\n");
        printf("Array size: %zu\n", n);
        printf("----------------------------------------\n");

        /* Sequential benchmark */
        prefix_sum_seq(input, seq_output, n);

        double seq_time = benchmark_function(
            prefix_sum_seq,
            input,
            seq_output,
            n
        );

        printf("Sequential final result: %.10f\n",
               seq_output[n - 1]);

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
            prefix_sum_omp(input, omp_output, n);

            if (!results_match(seq_output, omp_output, n)) {
                printf("Validation FAILED with %d threads!\n",
                       threads);

                free(input);
                free(seq_output);
                free(omp_output);

                return EXIT_FAILURE;
            }

            double omp_time = benchmark_function(
                prefix_sum_omp,
                input,
                omp_output,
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
        free(seq_output);
        free(omp_output);
    }

    printf("\n========================================\n");
    printf("       BENCHMARK COMPLETED              \n");
    printf("========================================\n");

    return EXIT_SUCCESS;
}

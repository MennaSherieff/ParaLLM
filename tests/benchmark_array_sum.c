#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <stddef.h>
#include <time.h>
#include <omp.h>

#include "../benchmarks/common/array_sum.h"

#define WARMUP 3
#define REPETITIONS 21
#define TOLERANCE 1e-8

typedef double (*sum_function)(const double *, size_t);

volatile double benchmark_sink = 0.0;

/* Return elapsed time in milliseconds */
double get_time_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);

    return ts.tv_sec * 1000.0 +
           ts.tv_nsec / 1000000.0;
}

/* Compare two values using a relative tolerance */
int results_match(double a, double b) {
    double scale = fmax(1.0, fmax(fabs(a), fabs(b)));
    return fabs(a - b) <= TOLERANCE * scale;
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

/* Benchmark a summation function */
double benchmark_function(
    sum_function function,
    const double *input,
    size_t n
) {
    double times[REPETITIONS];

    /* Warm-up */
    for (int i = 0; i < WARMUP; i++) {
        benchmark_sink = function(input, n);
    }

    /* Measured repetitions */
    for (int i = 0; i < REPETITIONS; i++) {
        double start = get_time_ms();

        double result = function(input, n);

        double end = get_time_ms();

        benchmark_sink = result;
        times[i] = end - start;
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
    printf("       ARRAY SUMMATION BENCHMARK        \n");
    printf("========================================\n");
    printf("Warm-up iterations: %d\n", WARMUP);
    printf("Measured repetitions: %d\n", REPETITIONS);

    for (int s = 0; s < num_sizes; s++) {

        size_t n = sizes[s];

        double *input = malloc(n * sizeof(double));

        if (!input) {
            printf("Memory allocation failed for N=%zu\n", n);
            return 1;
        }

        /* Initialize deterministic input */
        for (size_t i = 0; i < n; i++) {
            input[i] = (double)(i % 100) - 50.0;
        }

        printf("\n----------------------------------------\n");
        printf("Array size: %zu\n", n);
        printf("----------------------------------------\n");

        /* Sequential benchmark */
        double seq_result = array_sum_seq(input, n);

        double seq_time = benchmark_function(
            array_sum_seq, input, n
        );

        printf("Sequential result: %.10f\n", seq_result);
        printf("Sequential time: %.3f ms\n\n", seq_time);

        printf("%-10s %-15s %-15s %-15s\n",
               "Threads", "Time (ms)", "Speedup", "Efficiency");

        for (int t = 0; t < num_thread_counts; t++) {

            int threads = thread_counts[t];

            omp_set_num_threads(threads);

            double omp_result = array_sum_omp(input, n);

            /* Validate result before benchmarking */
            if (!results_match(seq_result, omp_result)) {
                printf("Validation FAILED with %d threads!\n",
                       threads);

                free(input);
                return 1;
            }

            double omp_time = benchmark_function(
                array_sum_omp, input, n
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
    }

    printf("\n========================================\n");
    printf("       BENCHMARK COMPLETED              \n");
    printf("========================================\n");

    return 0;
}

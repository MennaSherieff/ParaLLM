
#define _POSIX_C_SOURCE 200809L

#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <math.h>
#include <omp.h>

#include "../benchmarks/common/vector_add.h"

#define N 5000000
#define WARMUP 3
#define REPETITIONS 21

/* High-resolution timer */
double get_time(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);

    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

/* Calculate median */
int compare_doubles(const void *a, const void *b) {
    double x = *(const double *)a;
    double y = *(const double *)b;

    return (x > y) - (x < y);
}

double median(double times[]) {
    qsort(times, REPETITIONS, sizeof(double),
          compare_doubles);

    return times[REPETITIONS / 2];
}

/* Validate all output elements */
int validate(
    const double *a,
    const double *b,
    const double *c,
    size_t n
) {
    for (size_t i = 0; i < n; i++) {
        if (fabs(c[i] - (a[i] + b[i])) > 1e-9) {
            printf("Validation failed at index %zu\n", i);
            return 0;
        }
    }

    return 1;
}

/* Calculate checksum outside timed region */
double checksum(const double *c, size_t n) {
    double sum = 0.0;

    for (size_t i = 0; i < n; i++) {
        sum += c[i];
    }

    return sum;
}

/* Measure sequential implementation */
double benchmark_sequential(
    const double *a,
    const double *b,
    double *c,
    size_t n
) {
    double times[REPETITIONS];

    for (int i = 0; i < WARMUP; i++) {
        vector_add_seq(a, b, c, n);
    }

    for (int i = 0; i < REPETITIONS; i++) {
        double start = get_time();

        vector_add_seq(a, b, c, n);

        double end = get_time();

        times[i] = end - start;
    }

    return median(times);
}

/* Measure OpenMP implementation */
double benchmark_openmp(
    const double *a,
    const double *b,
    double *c,
    size_t n,
    int threads
) {
    double times[REPETITIONS];

    omp_set_dynamic(0);
    omp_set_num_threads(threads);

    for (int i = 0; i < WARMUP; i++) {
        vector_add_omp(a, b, c, n);
    }

    for (int i = 0; i < REPETITIONS; i++) {
        double start = get_time();

        vector_add_omp(a, b, c, n);

        double end = get_time();

        times[i] = end - start;
    }

    return median(times);
}

int main(void) {

    size_t n = N;

    double *a = malloc(n * sizeof(double));
    double *b = malloc(n * sizeof(double));
    double *c_seq = malloc(n * sizeof(double));
    double *c_omp = malloc(n * sizeof(double));

    if (!a || !b || !c_seq || !c_omp) {
        fprintf(stderr, "Memory allocation failed\n");

        free(a);
        free(b);
        free(c_seq);
        free(c_omp);

        return 1;
    }

    /* Deterministic input generation */
    for (size_t i = 0; i < n; i++) {
        a[i] = (double)(i % 100);
        b[i] = (double)(i % 50);
    }

    printf("====================================\n");
    printf("       VECTOR ADDITION B01          \n");
    printf("====================================\n");

    printf("Elements: %zu\n", n);
    printf("Warm-up iterations: %d\n", WARMUP);
    printf("Measured repetitions: %d\n", REPETITIONS);

    /* Sequential baseline */
    double seq_time = benchmark_sequential(
        a, b, c_seq, n
    );

    if (!validate(a, b, c_seq, n)) {
        return 1;
    }

    double seq_checksum = checksum(c_seq, n);

    printf("\nSequential: %.3f ms\n",
           seq_time * 1000.0);

    printf("\n------------------------------------\n");
    printf("OpenMP performance\n");
    printf("------------------------------------\n");

    printf("%-12s %-14s %-12s %-12s\n",
           "Threads", "Time (ms)", "Speedup", "Efficiency");

    int thread_counts[] = {1, 2, 4, 8};

    for (int i = 0; i < 4; i++) {

        int threads = thread_counts[i];

        double omp_time = benchmark_openmp(
            a, b, c_omp, n, threads
        );

        if (!validate(a, b, c_omp, n)) {
            return 1;
        }

        double omp_checksum = checksum(c_omp, n);

        if (fabs(seq_checksum - omp_checksum) > 1e-6) {
            printf("Checksum mismatch!\n");
            return 1;
        }

        double speedup = seq_time / omp_time;

        double efficiency = speedup / threads * 100.0;

        printf("%-12d %-14.3f %-12.2fx %-12.2f%%\n",
               threads,
               omp_time * 1000.0,
               speedup,
               efficiency);
    }

    printf("\nFull output validation: PASSED\n");
    printf("Sequential/OpenMP checksums: MATCH\n");

    free(a);
    free(b);
    free(c_seq);
    free(c_omp);

    return 0;
}

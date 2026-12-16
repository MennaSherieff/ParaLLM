
#define _POSIX_C_SOURCE 200809L

#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <math.h>
#include <omp.h>
#include "../benchmarks/common/matrix_multiply.h"

#define N 512
#define WARMUP 3
#define REPETITIONS 21

double get_time(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

int compare_doubles(const void *a, const void *b) {
    double x = *(const double *)a;
    double y = *(const double *)b;
    return (x > y) - (x < y);
}

double median(double times[]) {
    qsort(times, REPETITIONS, sizeof(double), compare_doubles);
    return times[REPETITIONS / 2];
}

/* Validate all output elements */
int validate(
    const double *reference,
    const double *result,
    size_t size
) {
    for (size_t i = 0; i < size; i++) {
        if (fabs(reference[i] - result[i]) >
            1e-9 * fmax(1.0, fabs(reference[i]))) {
            printf("Validation failed at index %zu\n", i);
            return 0;
        }
    }

    return 1;
}

/* Calculate checksum outside timed region */
double checksum(const double *c, size_t size) {
    double sum = 0.0;

    for (size_t i = 0; i < size; i++) {
        sum += c[i];
    }

    return sum;
}

/* Benchmark sequential implementation */
double benchmark_sequential(
    const double *a,
    const double *b,
    double *c,
    int n
) {
    double times[REPETITIONS];

    for (int i = 0; i < WARMUP; i++) {
        matrix_multiply_seq(a, b, c, n);
    }

    for (int i = 0; i < REPETITIONS; i++) {
        double start = get_time();
        matrix_multiply_seq(a, b, c, n);
        double end = get_time();

        times[i] = end - start;
    }

    return median(times);
}

/* Benchmark OpenMP implementation */
double benchmark_openmp(
    const double *a,
    const double *b,
    double *c,
    int n,
    int threads
) {
    double times[REPETITIONS];

    omp_set_dynamic(0);
    omp_set_num_threads(threads);

    for (int i = 0; i < WARMUP; i++) {
        matrix_multiply_omp(a, b, c, n);
    }

    for (int i = 0; i < REPETITIONS; i++) {
        double start = get_time();
        matrix_multiply_omp(a, b, c, n);
        double end = get_time();

        times[i] = end - start;
    }

    return median(times);
}

int main(void) {
    size_t size = (size_t)N * N;

    double *a = malloc(size * sizeof(double));
    double *b = malloc(size * sizeof(double));
    double *c_seq = malloc(size * sizeof(double));
    double *c_omp = malloc(size * sizeof(double));

    if (!a || !b || !c_seq || !c_omp) {
        fprintf(stderr, "Memory allocation failed\n");

        free(a);
        free(b);
        free(c_seq);
        free(c_omp);

        return 1;
    }

    /* Deterministic input generation */
    for (size_t i = 0; i < size; i++) {
        a[i] = (double)((i * 7 + 3) % 100) / 100.0;
        b[i] = (double)((i * 11 + 5) % 100) / 100.0;
    }

    printf("====================================\n");
    printf("       MATRIX MULTIPLICATION B01    \n");
    printf("====================================\n");

    printf("Matrix dimensions: %d x %d\n", N, N);
    printf("Warm-up iterations: %d\n", WARMUP);
    printf("Measured repetitions: %d\n", REPETITIONS);

    /* Sequential baseline */
    double seq_time = benchmark_sequential(
        a, b, c_seq, N
    );

    if (!validate(c_seq, c_seq, size)) {
        return 1;
    }

    double seq_checksum = checksum(c_seq, size);

    printf("\nSequential: %.3f ms\n", seq_time * 1000.0);

    printf("\n------------------------------------\n");
    printf("OpenMP performance\n");
    printf("------------------------------------\n");

    printf("%-12s %-14s %-12s %-12s\n",
           "Threads", "Time (ms)", "Speedup", "Efficiency");

    int thread_counts[] = {1, 2, 4, 8};

    for (int i = 0; i < 4; i++) {
        int threads = thread_counts[i];

        double omp_time = benchmark_openmp(
            a, b, c_omp, N, threads
        );

        if (!validate(c_seq, c_omp, size)) {
            return 1;
        }

        double omp_checksum = checksum(c_omp, size);

        if (fabs(seq_checksum - omp_checksum) >
            1e-9 * fmax(1.0, fabs(seq_checksum))) {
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

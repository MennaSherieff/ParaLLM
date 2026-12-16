#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <stddef.h>

#include "../benchmarks/common/array_sum.h"

#define TOLERANCE 1e-8

int main(void) {

    /* Test empty input */
    if (array_sum_seq(NULL, 0) != 0.0 ||
        array_sum_omp(NULL, 0) != 0.0) {
        printf("FAILED: Empty input test\n");
        return 1;
    }

    /* Test single element */
    double single[] = {42.5};

    if (fabs(array_sum_seq(single, 1) - 42.5) > TOLERANCE ||
        fabs(array_sum_omp(single, 1) - 42.5) > TOLERANCE) {
        printf("FAILED: Single element test\n");
        return 1;
    }

    /* Test mixed positive and negative values */
    double values[] = {10.0, -5.0, 3.5, -2.5, 4.0};
    double expected = 10.0;

    double seq_result = array_sum_seq(values, 5);
    double omp_result = array_sum_omp(values, 5);

    if (fabs(seq_result - expected) > TOLERANCE ||
        fabs(omp_result - expected) > TOLERANCE) {
        printf("FAILED: Mixed values test\n");
        return 1;
    }

    /* Test a larger deterministic array */
    const size_t n = 1000000;
    double *input = malloc(n * sizeof(double));

    if (!input) {
        printf("Memory allocation failed\n");
        return 1;
    }

    for (size_t i = 0; i < n; i++) {
        input[i] = (double)(i % 100) - 50.0;
    }

    seq_result = array_sum_seq(input, n);
    omp_result = array_sum_omp(input, n);

    if (fabs(seq_result - omp_result) > TOLERANCE) {
        printf("FAILED: Sequential and OpenMP results differ\n");
        free(input);
        return 1;
    }

    printf("Empty input: PASSED\n");
    printf("Single element: PASSED\n");
    printf("Mixed values: PASSED\n");
    printf("Large array: PASSED\n");
    printf("Sequential result: %.10f\n", seq_result);
    printf("OpenMP result: %.10f\n", omp_result);
    printf("All tests PASSED\n");

    free(input);

    return 0;
}

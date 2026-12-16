
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <stddef.h>

#include "../benchmarks/common/prefix_sum.h"

#define TOLERANCE 1e-8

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

int main(void) {

    /* Test empty input */
    prefix_sum_seq(NULL, NULL, 0);
    prefix_sum_omp(NULL, NULL, 0);

    printf("Empty input: PASSED\n");

    /* Test single element */
    double single[] = {42.5};
    double single_seq[1] = {0};
    double single_omp[1] = {0};

    prefix_sum_seq(single, single_seq, 1);
    prefix_sum_omp(single, single_omp, 1);

    if (single_seq[0] != 42.5 ||
        single_omp[0] != 42.5) {
        printf("FAILED: Single element\n");
        return EXIT_FAILURE;
    }

    printf("Single element: PASSED\n");

    /* Test normal prefix sum */
    double input[] = {1, 2, 3, 4, 5};
    double expected[] = {1, 3, 6, 10, 15};

    double seq_output[5] = {0};
    double omp_output[5] = {0};

    prefix_sum_seq(input, seq_output, 5);
    prefix_sum_omp(input, omp_output, 5);

    if (!results_match(seq_output, expected, 5) ||
        !results_match(omp_output, expected, 5)) {
        printf("FAILED: Normal prefix sum\n");
        return EXIT_FAILURE;
    }

    printf("Normal prefix sum: PASSED\n");

    /* Test mixed positive and negative values */
    double mixed[] = {10.0, -5.0, 3.5, -2.5, 4.0};
    double mixed_expected[] = {10.0, 5.0, 8.5, 6.0, 10.0};

    double mixed_seq[5] = {0};
    double mixed_omp[5] = {0};

    prefix_sum_seq(mixed, mixed_seq, 5);
    prefix_sum_omp(mixed, mixed_omp, 5);

    if (!results_match(mixed_seq, mixed_expected, 5) ||
        !results_match(mixed_omp, mixed_expected, 5)) {
        printf("FAILED: Mixed values\n");
        return EXIT_FAILURE;
    }

    printf("Mixed values: PASSED\n");

    /* Test sequential/OpenMP consistency */
    if (!results_match(seq_output, omp_output, 5)) {
        printf("FAILED: Sequential/OpenMP consistency\n");
        return EXIT_FAILURE;
    }

    printf("Sequential/OpenMP consistency: PASSED\n");

    /* Test in-place operation */
    double inplace[] = {1, 2, 3, 4, 5};

    prefix_sum_seq(inplace, inplace, 5);

    if (!results_match(inplace, expected, 5)) {
        printf("FAILED: In-place operation\n");
        return EXIT_FAILURE;
    }

    printf("In-place operation: PASSED\n");

    /* Test large deterministic array */
    const size_t n = 1000000;

    double *large_input = malloc(n * sizeof(double));
    double *large_seq = malloc(n * sizeof(double));
    double *large_omp = malloc(n * sizeof(double));

    if (!large_input || !large_seq || !large_omp) {
        printf("Memory allocation failed\n");

        free(large_input);
        free(large_seq);
        free(large_omp);

        return EXIT_FAILURE;
    }

    for (size_t i = 0; i < n; i++) {
        large_input[i] = (double)(i % 100) - 50.0;
    }

    prefix_sum_seq(large_input, large_seq, n);
    prefix_sum_omp(large_input, large_omp, n);

    if (!results_match(large_seq, large_omp, n)) {
        printf("FAILED: Large array consistency\n");

        free(large_input);
        free(large_seq);
        free(large_omp);

        return EXIT_FAILURE;
    }

    printf("Large array: PASSED\n");

    printf("Sequential final sum: %.10f\n", large_seq[n - 1]);
    printf("OpenMP final sum: %.10f\n", large_omp[n - 1]);

    printf("All tests PASSED\n");

    free(large_input);
    free(large_seq);
    free(large_omp);

    return EXIT_SUCCESS;
}

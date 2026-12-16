
#include <stdio.h>
#include <stdlib.h>
#include <stddef.h>

#include "../benchmarks/common/histogram.h"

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

int main(void) {

    size_t seq_hist[HISTOGRAM_BINS];
    size_t omp_hist[HISTOGRAM_BINS];

    /* Test empty input */
    histogram_seq(NULL, seq_hist, 0);
    histogram_omp(NULL, omp_hist, 0);

    for (size_t i = 0; i < HISTOGRAM_BINS; i++) {
        if (seq_hist[i] != 0 || omp_hist[i] != 0) {
            printf("FAILED: Empty input\n");
            return EXIT_FAILURE;
        }
    }

    printf("Empty input: PASSED\n");

    /* Test single element */
    unsigned char single[] = {42};

    histogram_seq(single, seq_hist, 1);
    histogram_omp(single, omp_hist, 1);

    if (seq_hist[42] != 1 ||
        omp_hist[42] != 1 ||
        !results_match(seq_hist, omp_hist)) {
        printf("FAILED: Single element\n");
        return EXIT_FAILURE;
    }

    printf("Single element: PASSED\n");

    /* Test normal histogram */
    unsigned char input[] = {
        1, 2, 1, 3, 2, 1, 5, 3
    };

    size_t expected[HISTOGRAM_BINS] = {0};

    expected[1] = 3;
    expected[2] = 2;
    expected[3] = 2;
    expected[5] = 1;

    histogram_seq(input, seq_hist, 8);
    histogram_omp(input, omp_hist, 8);

    if (!results_match(seq_hist, expected) ||
        !results_match(omp_hist, expected)) {
        printf("FAILED: Normal histogram\n");
        return EXIT_FAILURE;
    }

    printf("Normal histogram: PASSED\n");

    /* Test repeated values */
    unsigned char repeated[1000];

    for (size_t i = 0; i < 1000; i++) {
        repeated[i] = 7;
    }

    histogram_seq(repeated, seq_hist, 1000);
    histogram_omp(repeated, omp_hist, 1000);

    if (seq_hist[7] != 1000 ||
        omp_hist[7] != 1000 ||
        !results_match(seq_hist, omp_hist)) {
        printf("FAILED: Repeated values\n");
        return EXIT_FAILURE;
    }

    printf("Repeated values: PASSED\n");

    /* Test all 256 possible values */
    unsigned char all_values[HISTOGRAM_BINS];

    for (size_t i = 0; i < HISTOGRAM_BINS; i++) {
        all_values[i] = (unsigned char)i;
    }

    histogram_seq(all_values, seq_hist, HISTOGRAM_BINS);
    histogram_omp(all_values, omp_hist, HISTOGRAM_BINS);

    for (size_t i = 0; i < HISTOGRAM_BINS; i++) {
        if (seq_hist[i] != 1 || omp_hist[i] != 1) {
            printf("FAILED: All 256 values\n");
            return EXIT_FAILURE;
        }
    }

    printf("All 256 values: PASSED\n");

    /* Test large deterministic input */
    const size_t n = 1000000;

    unsigned char *large_input =
        malloc(n * sizeof(unsigned char));

    if (large_input == NULL) {
        printf("Memory allocation failed\n");
        return EXIT_FAILURE;
    }

    for (size_t i = 0; i < n; i++) {
        large_input[i] = (unsigned char)(i % HISTOGRAM_BINS);
    }

    histogram_seq(large_input, seq_hist, n);
    histogram_omp(large_input, omp_hist, n);

    if (!results_match(seq_hist, omp_hist)) {
        printf("FAILED: Large array consistency\n");
        free(large_input);
        return EXIT_FAILURE;
    }

    /* Verify total count */
    size_t total = 0;

    for (size_t i = 0; i < HISTOGRAM_BINS; i++) {
        total += seq_hist[i];
    }

    if (total != n) {
        printf("FAILED: Total histogram count\n");
        free(large_input);
        return EXIT_FAILURE;
    }

    printf("Large array: PASSED\n");
    printf("Total histogram count: %zu\n", total);

    printf("Sequential/OpenMP consistency: PASSED\n");
    printf("All tests PASSED\n");

    free(large_input);

    return EXIT_SUCCESS;
}

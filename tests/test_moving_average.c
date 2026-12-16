
#include <stdio.h>
#include <stdlib.h>
#include <math.h>

#include "../benchmarks/common/moving_average.h"

#define TOLERANCE 1e-9

int results_match(
    const double *a,
    const double *b,
    size_t n
) {
    for (size_t i = 0; i < n; i++) {
        if (fabs(a[i] - b[i]) > TOLERANCE) {
            return 0;
        }
    }

    return 1;
}

int main(void) {

    /* Test normal moving average */
    double input[] = {1, 2, 3, 4, 5, 6};
    double expected[] = {2, 3, 4, 5};

    double seq_output[4] = {0};
    double omp_output[4] = {0};

    moving_average_seq(input, seq_output, 6, 3);
    moving_average_omp(input, omp_output, 6, 3);

    if (!results_match(seq_output, expected, 4) ||
        !results_match(omp_output, expected, 4)) {
        printf("FAILED: Normal moving average\n");
        return EXIT_FAILURE;
    }

    printf("Normal moving average: PASSED\n");

    /* Test window size of 1 */
    double single_window[6] = {0};

    moving_average_seq(input, single_window, 6, 1);

    if (!results_match(single_window, input, 6)) {
        printf("FAILED: Window size 1\n");
        return EXIT_FAILURE;
    }

    printf("Window size 1: PASSED\n");

    /* Test window size equal to array size */
    double full_window[1] = {0};

    moving_average_seq(input, full_window, 6, 6);

    if (fabs(full_window[0] - 3.5) > TOLERANCE) {
        printf("FAILED: Full window\n");
        return EXIT_FAILURE;
    }

    printf("Full window: PASSED\n");

    /* Test invalid window size */
    double invalid_output[6] = {0};

    moving_average_seq(input, invalid_output, 6, 7);
    moving_average_omp(input, invalid_output, 6, 7);

    for (size_t i = 0; i < 6; i++) {
        if (invalid_output[i] != 0.0) {
            printf("FAILED: Invalid window size\n");
            return EXIT_FAILURE;
        }
    }

    printf("Invalid window size: PASSED\n");

    /* Test empty input */
    moving_average_seq(NULL, NULL, 0, 1);
    moving_average_omp(NULL, NULL, 0, 1);

    printf("Empty input: PASSED\n");

    /* Test sequential/OpenMP consistency */
    const size_t n = 100000;
    const size_t window = 100;
    const size_t output_size = n - window + 1;

    double *large_input = malloc(n * sizeof(double));
    double *large_seq = malloc(output_size * sizeof(double));
    double *large_omp = malloc(output_size * sizeof(double));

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

    moving_average_seq(
        large_input, large_seq, n, window
    );

    moving_average_omp(
        large_input, large_omp, n, window
    );

    if (!results_match(large_seq, large_omp, output_size)) {
        printf("FAILED: Sequential/OpenMP consistency\n");

        free(large_input);
        free(large_seq);
        free(large_omp);

        return EXIT_FAILURE;
    }

    printf("Sequential/OpenMP consistency: PASSED\n");
    printf("Large input: PASSED\n");

    printf("All tests PASSED\n");

    free(large_input);
    free(large_seq);
    free(large_omp);

    return EXIT_SUCCESS;
}

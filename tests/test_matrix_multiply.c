
#include <stdio.h>
#include <stdlib.h>
#include <math.h>

#include "../benchmarks/common/matrix_multiply.h"

#define N 3
#define TOLERANCE 1e-9

int main(void) {
    const double a[N * N] = {
        1, 2, 3,
        4, 5, 6,
        7, 8, 9
    };

    const double b[N * N] = {
        9, 8, 7,
        6, 5, 4,
        3, 2, 1
    };

    double c_seq[N * N] = {0};
    double c_omp[N * N] = {0};

    const double expected[N * N] = {
        30, 24, 18,
        84, 69, 54,
        138, 114, 90
    };

    matrix_multiply_seq(a, b, c_seq, N);
    matrix_multiply_omp(a, b, c_omp, N);

    int passed = 1;

    for (size_t i = 0; i < N * N; i++) {
        if (fabs(c_seq[i] - expected[i]) > TOLERANCE ||
            fabs(c_omp[i] - expected[i]) > TOLERANCE ||
            fabs(c_seq[i] - c_omp[i]) > TOLERANCE) {
            passed = 0;
            break;
        }
    }

    printf("Sequential implementation: %s\n",
           passed ? "PASSED" : "FAILED");

    if (!passed) {
        return EXIT_FAILURE;
    }

    printf("OpenMP implementation: PASSED\n");
    printf("Output comparison: PASSED\n");

    printf("Result:\n");
    for (size_t i = 0; i < N; i++) {
        for (size_t j = 0; j < N; j++) {
            printf("%.0f ", c_seq[i * N + j]);
        }
        printf("\n");
    }

    return EXIT_SUCCESS;
}

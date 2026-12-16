
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <stddef.h>

#include "../benchmarks/common/vector_add.h"

int main(void) {

    const size_t n = 1000000;

    double *a = malloc(n * sizeof(double));
    double *b = malloc(n * sizeof(double));
    double *c_seq = malloc(n * sizeof(double));
    double *c_omp = malloc(n * sizeof(double));

    if (!a || !b || !c_seq || !c_omp) {
        printf("Memory allocation failed\n");

        free(a);
        free(b);
        free(c_seq);
        free(c_omp);

        return 1;
    }

    /* Initialize deterministic inputs */
    for (size_t i = 0; i < n; i++) {
        a[i] = (double)(i % 100);
        b[i] = (double)(i % 50);
    }

    /* Execute both implementations */
    vector_add_seq(a, b, c_seq, n);
    vector_add_omp(a, b, c_omp, n);

    /* Validate all elements */
    for (size_t i = 0; i < n; i++) {

        double expected = a[i] + b[i];

        if (fabs(c_seq[i] - expected) > 1e-9 ||
            fabs(c_omp[i] - expected) > 1e-9) {

            printf("FAILED at index %zu\n", i);

            free(a);
            free(b);
            free(c_seq);
            free(c_omp);

            return 1;
        }
    }

    printf("Sequential: PASSED\n");
    printf("OpenMP: PASSED\n");
    printf("Full output validation: PASSED\n");
    printf("Elements tested: %zu\n", n);

    free(a);
    free(b);
    free(c_seq);
    free(c_omp);

    return 0;
}


#ifndef MATRIX_MULTIPLY_H
#define MATRIX_MULTIPLY_H

#include <stddef.h>

void matrix_multiply_seq(
    const double *a,
    const double *b,
    double *c,
    size_t n
);

void matrix_multiply_omp(
    const double *a,
    const double *b,
    double *c,
    size_t n
);

#endif

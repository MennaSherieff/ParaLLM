
#ifndef VECTOR_ADD_H
#define VECTOR_ADD_H

#include <stddef.h>

/* Sequential implementation */
void vector_add_seq(
    const double *a,
    const double *b,
    double *c,
    size_t n
);

/* Manual OpenMP implementation */
void vector_add_omp(
    const double *a,
    const double *b,
    double *c,
    size_t n
);

#endif

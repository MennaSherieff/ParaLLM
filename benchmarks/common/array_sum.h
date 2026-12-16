#ifndef ARRAY_SUM_H
#define ARRAY_SUM_H

#include <stddef.h>

/* Sequential implementation */
double array_sum_seq(
    const double *input,
    size_t n
);

/* Manual OpenMP implementation */
double array_sum_omp(
    const double *input,
    size_t n
);

#endif

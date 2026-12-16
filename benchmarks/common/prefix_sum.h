
#ifndef PREFIX_SUM_H
#define PREFIX_SUM_H

#include <stddef.h>

/* Sequential implementation */
void prefix_sum_seq(
    const double *input,
    double *output,
    size_t n
);

/* Manual OpenMP implementation */
void prefix_sum_omp(
    const double *input,
    double *output,
    size_t n
);

#endif

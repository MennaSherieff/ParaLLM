
#ifndef MOVING_AVERAGE_H
#define MOVING_AVERAGE_H

#include <stddef.h>

/* Sequential implementation */
void moving_average_seq(
    const double *input,
    double *output,
    size_t n,
    size_t window_size
);

/* Manual OpenMP implementation */
void moving_average_omp(
    const double *input,
    double *output,
    size_t n,
    size_t window_size
);

#endif

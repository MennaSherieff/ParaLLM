
#ifndef HISTOGRAM_H
#define HISTOGRAM_H

#include <stddef.h>

#define HISTOGRAM_BINS 256

/* Sequential implementation */
void histogram_seq(
    const unsigned char *input,
    size_t *histogram,
    size_t n
);

/* Manual OpenMP implementation */
void histogram_omp(
    const unsigned char *input,
    size_t *histogram,
    size_t n
);

#endif

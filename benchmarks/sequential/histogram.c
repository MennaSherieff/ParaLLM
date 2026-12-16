
#include "../common/histogram.h"

void histogram_seq(
    const unsigned char *input,
    size_t *histogram,
    size_t n
) {
    if (histogram == NULL) {
        return;
    }

    /* Initialize histogram */
    for (size_t i = 0; i < HISTOGRAM_BINS; i++) {
        histogram[i] = 0;
    }

    if (input == NULL) {
        return;
    }

    /* Count occurrences */
    for (size_t i = 0; i < n; i++) {
        histogram[input[i]]++;
    }
}

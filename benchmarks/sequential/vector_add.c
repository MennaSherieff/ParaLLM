
#include "../common/vector_add.h"

void vector_add_seq(
    const double *a,
    const double *b,
    double *c,
    size_t n
) {
    for (size_t i = 0; i < n; i++) {
        c[i] = a[i] + b[i];
    }
}

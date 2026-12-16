
#include "../common/vector_add.h"

void vector_add_omp(
    const double *a,
    const double *b,
    double *c,
    size_t n
) {
    #pragma omp parallel for default(none) \
        shared(a, b, c, n) schedule(static)

    for (size_t i = 0; i < n; i++) {
        c[i] = a[i] + b[i];
    }
}

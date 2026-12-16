#include "../common/array_sum.h"

double array_sum_omp(
    const double *input,
    size_t n
) {
    double sum = 0.0;

    #pragma omp parallel for default(none) \
        shared(input, n) reduction(+:sum) schedule(static)

    for (size_t i = 0; i < n; i++) {
        sum += input[i];
    }

    return sum;
}

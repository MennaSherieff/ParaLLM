#include "../common/array_sum.h"

double array_sum_seq(
    const double *input,
    size_t n
) {
    double sum = 0.0;

    for (size_t i = 0; i < n; i++) {
        sum += input[i];
    }

    return sum;
}

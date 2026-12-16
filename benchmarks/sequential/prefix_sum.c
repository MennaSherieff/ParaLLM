
#include "../common/prefix_sum.h"

void prefix_sum_seq(
    const double *input,
    double *output,
    size_t n
) {
    if (input == NULL || output == NULL || n == 0) {
        return;
    }

    double sum = 0.0;

    for (size_t i = 0; i < n; i++) {
        sum += input[i];
        output[i] = sum;
    }
}

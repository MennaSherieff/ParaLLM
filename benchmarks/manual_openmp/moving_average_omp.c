
#include "../common/moving_average.h"

void moving_average_omp(
    const double *input,
    double *output,
    size_t n,
    size_t window_size
) {
    if (input == NULL || output == NULL ||
        window_size == 0 || window_size > n) {
        return;
    }

    size_t output_size = n - window_size + 1;

    #pragma omp parallel for default(none) \
        shared(input, output, output_size, window_size) \
        schedule(static)

    for (size_t i = 0; i < output_size; i++) {
        double sum = 0.0;

        for (size_t j = 0; j < window_size; j++) {
            sum += input[i + j];
        }

        output[i] = sum / window_size;
    }
}

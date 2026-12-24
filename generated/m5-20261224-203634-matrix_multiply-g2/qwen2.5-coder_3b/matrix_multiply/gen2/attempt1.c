/* ANALYSIS:
   - The matrix_multiply_seq function performs a matrix multiplication of two n x n matrices.
   - The outer loop (i) and the innermost loop (k) are candidates for parallelization because they do not depend on each other.
   - The middle loop (j) depends on the sum calculated in the innermost loop, so it cannot be parallelized.
   - The dependency between the innermost loop and the middle loop is loop-carried.
   - The function uses shared variables (a, b, c, n) and private variables (sum).
   - The function does not have any data races.
   - The function does not have any pointer aliasing or side effects of function calls.
   - The function can be parallelized by splitting the outer loop into multiple threads.
   - The overhead of parallelization is justified for the amount of work.
*/

#include "../common/matrix_multiply.h"
#include <omp.h>

void matrix_multiply_omp(
    const double *a,
    const double *b,
    double *c,
    size_t n
) {
    if (n == 0) return; // Handle empty input

    #pragma omp parallel for collapse(2)
    for (size_t i = 0; i < n; i++) {
        for (size_t j = 0; j < n; j++) {
            double sum = 0.0;

            for (size_t k = 0; k < n; k++) {
                sum += a[i * n + k] * b[k * n + j];
            }

            c[i * n + j] = sum;
        }
    }
}

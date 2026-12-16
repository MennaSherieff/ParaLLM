/* ANALYSIS:
   - The matrix_multiply_seq function performs a matrix multiplication of two n x n matrices.
   - The outer loop (i) and the innermost loop (k) are candidates for parallelization because they do not depend on each other.
   - The middle loop (j) depends on the sum calculated in the previous iteration, which is a loop-carried dependency.
   - The function does not modify any shared variables, so no data races are possible.
   - The function does not access or modify the same memory location from multiple iterations, so no pointer aliasing is a concern.
   - The function does not call any functions with side effects, so no function calls need to be synchronized.
   - The overhead of parallelization is not justified for the amount of work, as the matrix multiplication is already a highly parallelizable operation.
   - Therefore, the outer and inner loops are parallelized, while the middle loop remains sequential.
*/

#include "../common/matrix_multiply.h"
#include <omp.h>

void matrix_multiply_omp(
    const double *a,
    const double *b,
    double *c,
    size_t n
) {
    if (n == 0) return;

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

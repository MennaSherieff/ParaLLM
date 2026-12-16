/* ANALYSIS: 
   The matrix_multiply_seq function performs a matrix multiplication of two n x n matrices. 
   Each element of the resulting matrix c is calculated as the dot product of the corresponding row of matrix a 
   and the corresponding column of matrix b. The function uses a nested loop structure with three levels of iteration:
   - The outermost loop iterates over the rows of matrix c.
   - The middle loop iterates over the columns of matrix c.
   - The innermost loop iterates over the elements of the current row of matrix a and the current column of matrix b.
   The loop-carried dependency is between the innermost loop and the middle loop, as the value of 'sum' depends on the 
   previous iteration of 'k'. The outermost loop does not have a loop-carried dependency as it processes each row independently.
   The function uses shared variables 'a', 'b', and 'c' and private variables 'sum'. The function does not have any potential data races 
   as it only reads and writes to memory locations that are not accessed by other threads simultaneously.
   The function can be parallelized by splitting the outermost loop into multiple threads, as each thread can process a different row of matrix c independently.
   However, the overhead of parallelization may not be justified for small values of n, as the time taken to synchronize threads and manage shared memory may outweigh the benefits of parallel execution.
*/

#include "../common/matrix_multiply.h"
#include <omp.h>

void matrix_multiply_omp(
    const double *a,
    const double *b,
    double *c,
    size_t n
) {
    if (n == 0 || a == NULL || b == NULL || c == NULL) {
        return;
    }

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

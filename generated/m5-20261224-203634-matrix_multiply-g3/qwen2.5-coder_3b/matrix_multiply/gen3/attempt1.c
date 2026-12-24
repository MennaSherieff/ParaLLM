/* ANALYSIS: 
   The matrix_multiply_seq function performs a matrix multiplication of two n x n matrices. 
   Each element of the resulting matrix c is calculated as the dot product of the corresponding row of matrix a 
   and the corresponding column of matrix b. The function uses three nested loops: the outer loop iterates over 
   the rows of the resulting matrix, the middle loop iterates over the columns of the resulting matrix, and 
   the inner loop iterates over the elements of the rows and columns of the input matrices. 
   
   The main dependency in this kernel is the loop-carried dependency between the inner loop and the outer loop. 
   Each iteration of the inner loop depends on the result of the previous iteration of the inner loop to calculate 
   the current element of the resulting matrix. To avoid this dependency, we can parallelize the inner loop using OpenMP. 
   
   The outer loop and the middle loop are independent of each other and can be executed in parallel. 
   However, the inner loop cannot be executed in parallel because it depends on the result of the previous iteration of the inner loop. 
   
   Therefore, we will parallelize the inner loop using OpenMP and keep the outer and middle loops sequential. 
   
   The overhead of parallelization is justified for the amount of work because the inner loop is the most computationally intensive part of the kernel. 
   By parallelizing the inner loop, we can take advantage of multiple CPU cores to speed up the computation. 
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

    for (size_t i = 0; i < n; i++) {
        for (size_t j = 0; j < n; j++) {
            double sum = 0.0;

            #pragma omp parallel for reduction(+:sum)
            for (size_t k = 0; k < n; k++) {
                sum += a[i * n + k] * b[k * n + j];
            }

            c[i * n + j] = sum;
        }
    }
}

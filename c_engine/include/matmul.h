#ifndef MATMUL_H
#define MATMUL_H

#include "matrix.h"

/* 
 * Matrix multiplication
 
 * C = A × B
 
 * A: (M × K)
 * B: (K × N)
 * C: (M × N)
*/
void matmul(const Matrix *A, const Matrix *B, Matrix *C, int num_threads);


/* 
 * Matrix multiplication with logical transpose
 
 * C = A × B^T
 
 * A: (M × K)
 * B: (N × K)   (stored row-major)
 * C: (M × N)
 
 * Access pattern:
 * B[j*K + k]
*/
void matmul_transposed(const Matrix *A, const Matrix *B, Matrix *C, int num_threads);


/*
 * Add bias row-wise
 
 * For each row i:
 * C[i][j] += bias[j]
*/
void add_bias(Matrix *C, const float *bias);


/*
 * Zero matrix
*/
void zero_matrix(Matrix *C);

#endif
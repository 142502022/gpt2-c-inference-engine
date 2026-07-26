#ifndef MLP_H
#define MLP_H

#include "matrix.h"

/*
GPT-2 MLP (feedforward)

Input:
X: (T × C)

Weights:
W1: (C × 4C)
b1: (4C)
W2: (4C × C)
b2: (C)

Output:
out: (T × C)
*/
void mlp(const Matrix *X,
         const float *W1,
         const float *b1,
         const float *W2,
         const float *b2,
         Matrix *out,
         int num_threads);

#endif
#ifndef LAYERNORM_H
#define LAYERNORM_H

#include "matrix.h"

/*
LayerNorm (row-wise)

Input:
X: (T × C)

Parameters:
gamma: (C)
beta:  (C)

Output:
out: (T × C)
*/
void layernorm(const Matrix *X, const float *gamma, const float *beta, Matrix *out);

#endif
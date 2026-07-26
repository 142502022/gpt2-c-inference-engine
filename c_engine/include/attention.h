#ifndef ATTENTION_H
#define ATTENTION_H

#include "matrix.h"

/*
Multi-head self-attention (GPT-2 style)

Input:
X: (T × C)

Weights:
Wqkv: (C × 3C)
Wo:   (C × C)

Output:
out: (T × C)

Also outputs attention matrix (last layer, all heads):
attn: (num_heads × T × T)
*/
void attention(const Matrix *X,
               const float  *Wqkv,
               const float  *bqkv,
               const float  *Wo,
               const float  *bo,
               int           num_heads,
               Matrix       *out,
               float        *attn_out,
               int           num_threads,
               float        *Q,
               float        *K,
               float        *V,
               float        *Z,
               float        *scores);

#endif
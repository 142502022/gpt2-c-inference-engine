#ifndef TRANSFORMER_H
#define TRANSFORMER_H

#include "matrix.h"

/* One transformer block */
typedef struct {
    float *ln1_g;   // (C)
    float *ln1_b;   // (C)

    float *Wqkv;    // (C × 3C)
    float *bqkv;
    float *Wo;      // (C × C)
    float *bo;

    float *ln2_g;   // (C)
    float *ln2_b;   // (C)

    float *W1;      // (C × 4C)
    float *b1;      // (4C)
    float *W2;      // (4C × C)
    float *b2;      // (C)
} TransformerBlock;


/* Full model weights */
typedef struct {
    int n_layers;
    int n_heads;
    int C;          // embedding dim
    int V;          // vocab size

    float *wte;     // (V × C)
    float *wpe;     // (max_T × C)

    TransformerBlock *blocks;

    float *lnf_g;   // final LN gamma
    float *lnf_b;   // final LN beta
} GPT2;


/*
Forward pass

tokens: (T)
logits: (T × V)
attn_out: optional (heads × T × T)
*/
void transformer_forward(const GPT2 *model,
                         const int *tokens,
                         int T,
                         Matrix *logits,
                         float *attn_out,
                         int num_threads);

#endif
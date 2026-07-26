#include "transformer.h"
#include "matrix.h"
#include "matmul.h"
#include "layernorm.h"
#include "attention.h"
#include "mlp.h"

#include <stdlib.h>
#include <stdio.h>

/* ------------------------------------------------------------
 * Embedding lookup
 * X = token_embedding + positional_embedding
 * ------------------------------------------------------------ */
static void embed(const GPT2 *m, const int *tokens, int T, Matrix *X) {
    int C = m->C;
    float *x = DATAP(X);

    for (int i = 0; i < T; i++) {

        int tok = tokens[i];

        /* token safety check (IMPORTANT) */
        if (tok < 0 || tok >= m->V) {
            fprintf(stderr, "Invalid token %d at position %d\n", tok, i);
            exit(1);
        }

        float *row = x + i*C;

        const float *tok_emb = m->wte + tok*C;
        const float *pos_emb = m->wpe + i*C;

        for (int j = 0; j < C; j++) {
            row[j] = tok_emb[j] + pos_emb[j];
        }
    }
}


/* ------------------------------------------------------------
 * Residual connection: A += B
 * ------------------------------------------------------------ */
static void add_inplace(Matrix *A, const Matrix *B) {
    int size = ROWSP(A) * COLSP(A);

    float *a = DATAP(A);
    const float *b = DATAP(B);

    for (int i = 0; i < size; i++)
        a[i] += b[i];
}


/* ------------------------------------------------------------
 * Full transformer forward pass
 * ------------------------------------------------------------ */
void transformer_forward(const GPT2 *m,
                         const int *tokens,
                         int T,
                         Matrix *logits,
                         float *attn_out,
                         int num_threads)
{
    int C = m->C;
    int V = m->V;

    /* =========================================================
     * STEP 1: Embedding
     * ========================================================= */
    Matrix X = create_matrix(T, C);
    embed(m, tokens, T, &X);

    /* reusable buffers */
    Matrix X_ln   = create_matrix(T, C);
    Matrix X_attn = create_matrix(T, C);
    Matrix X_mlp  = create_matrix(T, C);

    float *Q = malloc(T * C * sizeof(float));
    float *K = malloc(T * C * sizeof(float));
    float *V_buf = malloc(T * C * sizeof(float));
    float *Z = malloc(T * C * sizeof(float));
    float *scores = malloc(m->n_heads * T * T * sizeof(float));

    if (!Q || !K || !V_buf || !Z || !scores) {
        fprintf(stderr, "malloc failed\n");
        exit(1);
    }

    /* =========================================================
     * STEP 2: Transformer blocks
     * ========================================================= */
    for (int l = 0; l < m->n_layers; l++) {

        TransformerBlock *blk = &m->blocks[l];

        /* ---------- LayerNorm 1 ---------- */
        layernorm(&X, blk->ln1_g, blk->ln1_b, &X_ln);

        /* ---------- Attention ---------- */
        float *attn_ptr = NULL;
        if (attn_out && l == m->n_layers - 1)
            attn_ptr = attn_out;   // only last layer

        attention(&X_ln,
          blk->Wqkv,
          blk->bqkv,
          blk->Wo,
          blk->bo,
          m->n_heads,
          &X_attn,
          attn_ptr,
          num_threads, Q, K, V_buf, Z, scores);

        /* residual */
        add_inplace(&X, &X_attn);

        /* ---------- LayerNorm 2 ---------- */
        layernorm(&X, blk->ln2_g, blk->ln2_b, &X_ln);

        /* ---------- MLP ---------- */
        mlp(&X_ln,
            blk->W1, blk->b1,
            blk->W2, blk->b2,
            &X_mlp,
            num_threads);

        /* residual */
        add_inplace(&X, &X_mlp);
    }

    /* =========================================================
     * STEP 3: Final LayerNorm
     * ========================================================= */
    layernorm(&X, m->lnf_g, m->lnf_b, &X_ln);

    /* =========================================================
     * STEP 4: Logits
     * logits = X @ wte^T
     * ========================================================= */
    Matrix Wte_mat = {V, C, (float*)m->wte};
    matmul_transposed(&X_ln, &Wte_mat, logits, num_threads);

    /* cleanup */
    free_matrix(&X);
    free_matrix(&X_ln);
    free_matrix(&X_attn);
    free_matrix(&X_mlp);

    free(Q);
    free(K);
    free(V_buf);
    free(Z);
    free(scores);
}
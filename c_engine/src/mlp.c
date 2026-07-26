#include "mlp.h"
#include "matmul.h"
#include "matrix.h"

#include <math.h>
#include <stdlib.h>
#include <stdio.h>

/* ───────────────────────────────────────────── */
/* GELU (approximation used in GPT-2) */
static inline float gelu(float x) {
    return 0.5f * x * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x)));
}

/* ───────────────────────────────────────────── */
void mlp(const Matrix *X,
         const float *W1,
         const float *b1,
         const float *W2,
         const float *b2,
         Matrix *out,
         int num_threads)
{
    int T = ROWSP(X);
    int C = COLSP(X);
    int hidden = 4 * C;

    /* ───────────── H = X @ W1 ───────────── */
    Matrix H = create_matrix(T, hidden);
    Matrix W1_mat = {C, hidden, (float*)W1};

    matmul(X, &W1_mat, &H, num_threads);

    float *h = DATA(H);

    /* ───────────── add bias + GELU ───────────── */
    for (int i = 0; i < T; i++) {
        float *row = h + i * hidden;

        for (int j = 0; j < hidden; j++) {
            float val = row[j] + b1[j];
            row[j] = gelu(val);
        }
    }

    /* ───────────── out = H @ W2 ───────────── */
    Matrix W2_mat = {hidden, C, (float*)W2};

    matmul(&H, &W2_mat, out, num_threads);

    float *y = DATAP(out);

    /* ───────────── add bias b2 ───────────── */
    for (int i = 0; i < T; i++) {
        float *row = y + i * C;

        for (int j = 0; j < C; j++) {
            row[j] += b2[j];
        }
    }

    free_matrix(&H);
}
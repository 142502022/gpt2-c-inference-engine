#include "attention.h"
#include "matmul.h"
#include "matrix.h"

#include <math.h>
#include <stdlib.h>
#include <stdio.h>
#include <string.h>

#define NEG_INF -1e10f

static void softmax_row(float *row, int len) {
    float max = row[0];
    for (int i = 1; i < len; i++)
        if (row[i] > max) max = row[i];

    float sum = 0.0f;
    for (int i = 0; i < len; i++) {
        row[i] = expf(row[i] - max);
        sum += row[i];
    }
    float inv = 1.0f / sum;
    for (int i = 0; i < len; i++)
        row[i] *= inv;
}


void attention(const Matrix *X,
               const float  *Wqkv,
               const float  *bqkv,
               const float  *Wo,
               const float  *bo,
               int           num_heads,
               Matrix *out,
               float *attn_out,
               int num_threads,
               float *Q,
               float *K,
               float *V,
               float *Z,
               float *scores)
{
    int T  = ROWSP(X);
    int C  = COLSP(X);
    int dh = C / num_heads;

    /* ── QKV projection ── */
    Matrix QKV      = create_matrix(T, 3 * C);
    Matrix Wqkv_mat = { C, 3 * C, (float *)Wqkv };
    matmul(X, &Wqkv_mat, &QKV, num_threads);

    float *qkv = DATA(QKV);
    for (int i = 0; i < T; i++) {
        float *row = qkv + i * (3 * C);
        for (int j = 0; j < 3 * C; j++)
            row[j] += bqkv[j];
    }

    /* ── Split Q K V ── */
    

    for (int i = 0; i < T; i++) {
        float *row = qkv + i * (3 * C);
        memcpy(Q + i * C, row,         C * sizeof(float));
        memcpy(K + i * C, row + C,     C * sizeof(float));
        memcpy(V + i * C, row + 2 * C, C * sizeof(float));
    }
    

    
    
    memset(Z, 0, T * C * sizeof(float));

    float scale = 1.0f / sqrtf((float)dh);

    for (int h = 0; h < num_heads; h++) {
        float *scores_h = scores + h * T * T;
        /* scores = Q @ K^T / sqrt(dh)  with causal mask */
        for (int i = 0; i < T; i++) {
            float *Qi = Q + i * C + h * dh;
            for (int j = 0; j < T; j++) {
                float *Kj = K + j * C + h * dh;

                /* FIX: double accumulator — matches NumPy dot product */
                double acc = 0.0;
                for (int d = 0; d < dh; d++)
                    acc += (double)Qi[d] * (double)Kj[d];

                float val = (float)acc * scale;
                scores_h[i * T + j] = (j > i) ? NEG_INF : val;
            }
        }

        for (int i = 0; i < T; i++)
            softmax_row(scores_h + i * T, T);

        if (attn_out)
            memcpy(attn_out + h * T * T, scores_h, T * T * sizeof(float));

        /* Z = A @ V */
        for (int i = 0; i < T; i++) {
            float *Zi = Z + i * C + h * dh;
            for (int d = 0; d < dh; d++) {
                double sum = 0.0;             
                for (int j = 0; j < T; j++)
                    sum += (double)scores_h[i * T + j] * (double)V[j * C + h * dh + d];
                Zi[d] = (float)sum;
            }
        }

    }



    /* ── Output projection ── */
    Matrix Zmat  = { T, C, Z };
    Matrix Wo_mat = { C, C, (float *)Wo };
    matmul(&Zmat, &Wo_mat, out, num_threads);

    float *y = DATAP(out);
    for (int i = 0; i < T; i++) {
        float *row = y + i * C;
        for (int j = 0; j < C; j++)
            row[j] += bo[j];
    }
    free_matrix(&QKV);

    
}
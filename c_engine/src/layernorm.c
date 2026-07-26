#include "layernorm.h"
#include "matrix.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

#define EPS 1e-5f

void layernorm(const Matrix *X,
               const float  *gamma,
               const float  *beta,
               Matrix       *out)
{
    int T = ROWSP(X);
    int C = COLSP(X);

    if (ROWSP(out) != T || COLSP(out) != C) {
        fprintf(stderr, "layernorm shape mismatch\n");
        exit(1);
    }

    const float *x = DATAP(X);
    float       *y = DATAP(out);

    for (int i = 0; i < T; i++) {
        const float *row     = x + i * C;
        float       *out_row = y + i * C;

        /* FIX: double accumulator for mean — matches NumPy */
        double mean = 0.0;
        for (int j = 0; j < C; j++)
            mean += (double)row[j];
        mean /= C;

        /* FIX: double accumulator for variance — matches NumPy */
        double var = 0.0;
        for (int j = 0; j < C; j++) {
            double diff = (double)row[j] - mean;
            var += diff * diff;
        }
        var /= C;

        float inv_std = 1.0f / sqrtf((float)var + EPS);

        for (int j = 0; j < C; j++) {
            float norm  = ((float)((double)row[j] - mean)) * inv_std;
            out_row[j]  = norm * gamma[j] + beta[j];
        }
    }
}
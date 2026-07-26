#include "matmul.h"
#include "matrix.h"
#include <pthread.h>
#include <string.h>
#include <stdio.h>
#include <stdlib.h>

void zero_matrix(Matrix *C) {
    memset(DATAP(C), 0, (size_t)ROWSP(C) * COLSP(C) * sizeof(float));
}

void add_bias(Matrix *C, const float *bias) {
    int rows = ROWSP(C);
    int cols = COLSP(C);
    float *c = DATAP(C);
    for (int i = 0; i < rows; i++) {
        float *row = c + i * cols;
        for (int j = 0; j < cols; j++)
            row[j] += bias[j];
    }
}

typedef struct {
    const float *A;
    const float *B;
    float       *C;
    int M, N, K;
    int row_start;
    int row_end;
} MatmulArgs;

// i -> k -> j
static void *matmul_worker(void *arg) {
    MatmulArgs *a = (MatmulArgs *)arg;
    const float *A = a->A;
    const float *B = a->B;
    float       *C = a->C;

    int N = a->N;
    int K = a->K;

    for (int i = a->row_start; i < a->row_end; i++) {
        float *Ci = C + i * N;

        for (int k = 0; k < K; k++) {
            float aik = A[i * K + k];     // load once
            const float *Bk = B + k * N;  // row of B

            for (int j = 0; j < N; j++) {
                Ci[j] += aik * Bk[j];
            }
        }
    }

    return NULL;
}

/* ── transposed worker — double accumulator ── */
static void *matmul_transposed_worker(void *arg) {
    MatmulArgs *a = (MatmulArgs *)arg;
    const float *A = a->A;
    const float *B = a->B;
    float       *C = a->C;
    int N = a->N, K = a->K;

    for (int i = a->row_start; i < a->row_end; i++) {
        const float *Ai = A + i * K;
        float       *Ci = C + i * N;

        for (int j = 0; j < N; j++) {
            const float *Bj = B + j * K;
            double acc = 0.0;                  /* FIX: double accumulator */
            for (int k = 0; k < K; k++)
                acc += (double)Ai[k] * (double)Bj[k];
            Ci[j] = (float)acc;
        }
    }
    return NULL;
}

/* ── dispatch helper ── */
static void run_threaded(void *(*worker)(void *),
                         const float *A, const float *B, float *C,
                         int M, int N, int K, int num_threads) {
    if (num_threads > M) num_threads = M;

    pthread_t  *threads = malloc(num_threads * sizeof(pthread_t));
    MatmulArgs *args    = malloc(num_threads * sizeof(MatmulArgs));

    int rows_per = M / num_threads;
    int rem      = M % num_threads;
    int cur      = 0;

    for (int t = 0; t < num_threads; t++) {
        int start = cur;
        int end   = start + rows_per + (t < rem ? 1 : 0);
        cur = end;
        args[t] = (MatmulArgs){ A, B, C, M, N, K, start, end };
        pthread_create(&threads[t], NULL, worker, &args[t]);
    }
    for (int t = 0; t < num_threads; t++)
        pthread_join(threads[t], NULL);

    free(threads);
    free(args);
}

void matmul(const Matrix *A, const Matrix *B, Matrix *C, int num_threads) {
    int M = ROWSP(A), K = COLSP(A), N = COLSP(B);

    if (K != ROWSP(B)) {
        fprintf(stderr, "matmul mismatch: (%d x %d) x (%d x %d)\n",
                M, K, ROWSP(B), N);
        exit(1);
    }

    zero_matrix(C);

    if ((long long)M * N * K < 100000 || num_threads <= 1) {
        MatmulArgs arg = { DATAP(A), DATAP(B), DATAP(C), M, N, K, 0, M };
        matmul_worker(&arg);
        return;
    }

    run_threaded(matmul_worker, DATAP(A), DATAP(B), DATAP(C),
                 M, N, K, num_threads);
}

void matmul_transposed(const Matrix *A, const Matrix *B, Matrix *C, int num_threads) {
    int M = ROWSP(A), K = COLSP(A), N = ROWSP(B);

    if (K != COLSP(B)) {
        fprintf(stderr, "matmul_transposed mismatch: (%d x %d) x (%d x %d)^T\n",
                M, K, ROWSP(B), COLSP(B));
        exit(1);
    }

    zero_matrix(C);

    if ((long long)M * N * K < 100000 || num_threads <= 1) {
        MatmulArgs arg = { DATAP(A), DATAP(B), DATAP(C), M, N, K, 0, M };
        matmul_transposed_worker(&arg);
        return;
    }

    run_threaded(matmul_transposed_worker, DATAP(A), DATAP(B), DATAP(C),
                 M, N, K, num_threads);
}
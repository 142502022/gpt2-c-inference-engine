#define _POSIX_C_SOURCE 199309L

#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#include "transformer.h"
#include "weights.h"
#include "utils.h"
#include "config.h"

/* ------------------------------------------------------------
 * Read tokens
 * ------------------------------------------------------------ */
int read_tokens(const char *path, int *tokens, int max_T) {
    FILE *f = fopen(path, "r");
    if (!f) {
        fprintf(stderr, "ERROR: cannot open tokens file %s\n", path);
        exit(1);
    }

    int T = 0;
    while (T < max_T && fscanf(f, "%d", &tokens[T]) == 1) {
        T++;
    }

    fclose(f);

    if (T == 0) {
        fprintf(stderr, "ERROR: no tokens found\n");
        exit(1);
    }

    return T;
}

/* ------------------------------------------------------------
 * Timer
 * ------------------------------------------------------------ */
double now() {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

/* ------------------------------------------------------------
 * MAIN
 * ------------------------------------------------------------ */
int main(int argc, char **argv) {

    if (argc < 4) {
        printf("Usage: %s <weights_dir> <tokens_file> <threads>\n", argv[0]);
        return 1;
    }

    const char *weights_dir = argv[1];
    const char *tokens_file = argv[2];
    int num_threads = atoi(argv[3]);

    /* --------------------------------------------------------
     * Model init
     * -------------------------------------------------------- */
    GPT2 model;
    model.C = D_MODEL;
    model.V = VOCAB_SIZE;
    model.n_layers = N_LAYERS;
    model.n_heads = N_HEADS;

    // printf("Loading weights...\n");
    load_gpt2(&model, weights_dir);

    /* --------------------------------------------------------
     * Read tokens
     * -------------------------------------------------------- */
    int tokens[MAX_RUNTIME_T];
    int T = read_tokens(tokens_file, tokens, MAX_RUNTIME_T);

    /* --------------------------------------------------------
     * Validate tokens (IMPORTANT)
     * -------------------------------------------------------- */
    for (int i = 0; i < T; i++) {
        if (tokens[i] < 0 || tokens[i] >= model.V) {
            fprintf(stderr, "Invalid token %d at pos %d\n", tokens[i], i);
            exit(1);
        }
    }

    /* --------------------------------------------------------
     * Output buffer
     * -------------------------------------------------------- */
    Matrix logits = create_matrix(T, model.V);
    float *attn = calloc(model.n_heads * T * T, sizeof(float));
    if (!attn) {
        fprintf(stderr, "ERROR: cannot allocate attention buffer\n");
        free_matrix(&logits);
        exit(1);
    }

    /* --------------------------------------------------------
     * Forward pass timing
     * -------------------------------------------------------- */
    double t0 = now();

    transformer_forward(&model, tokens, T, &logits, attn, num_threads);

    double t1 = now();

    /* --------------------------------------------------------
     * Get next token
     * -------------------------------------------------------- */
    float *last = logits.data + (T - 1) * model.V;
    int next_token = argmax(last, model.V);

    /* --------------------------------------------------------
     * Output (IMPORTANT for backend)
     * -------------------------------------------------------- */
    printf("%d\n", next_token);
    printf("C_TIME:%.6f\n", t1 - t0);
    printf("ATTN_HEADS:%d\n", model.n_heads);
    printf("ATTN_T:%d\n", T);
    for (int h = 0; h < model.n_heads; h++) {
        printf("ATTN_HEAD:%d", h);
        for (int i = 0; i < T * T; i++) {
            printf(" %.6f", attn[h * T * T + i]);
        }
        printf("\n");
    }

    /* --------------------------------------------------------
     * Cleanup
     * -------------------------------------------------------- */
    free_matrix(&logits);
    free(attn);
    // free_gpt2(&model);

    return 0;
}

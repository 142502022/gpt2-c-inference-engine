#include "weights.h"
#include "matrix.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ── path builder ───────────────────────────────────────────── */
static void make_path(char *out, const char *dir, const char *name) {
    sprintf(out, "%s/%s", dir, name);
}

/* ── load_raw: malloc a float array directly from .bin file ─── *
 * Does NOT use Matrix struct — avoids heap corruption on free() */
static float *load_raw(const char *path, int count) {
    FILE *f = fopen(path, "rb");
    if (!f) {
        fprintf(stderr, "ERROR: cannot open '%s'\n", path);
        exit(1);
    }

    float *buf = (float *)malloc(sizeof(float) * (size_t)count);
    if (!buf) {
        fprintf(stderr, "ERROR: malloc failed for '%s' (%d floats)\n",
                path, count);
        fclose(f);
        exit(1);
    }

    size_t n = fread(buf, sizeof(float), (size_t)count, f);
    fclose(f);

    if ((int)n != count) {
        fprintf(stderr,
                "ERROR: expected %d floats, got %zu from '%s'\n",
                count, n, path);
        free(buf);
        exit(1);
    }

    return buf;
}

/* ── convenience wrappers ───────────────────────────────────── */
static float *load_vec(const char *path, int size) {
    return load_raw(path, size);
}

static float *load_mat(const char *path, int rows, int cols) {
    return load_raw(path, rows * cols);
}

/* ── load_gpt2 ──────────────────────────────────────────────── */
void load_gpt2(GPT2 *m, const char *dir) {
    char path[512];
    char name[256];

    int L = m->n_layers;
    int C = m->C;
    int V = m->V;

    m->blocks = (TransformerBlock *)malloc(L * sizeof(TransformerBlock));
    if (!m->blocks) {
        fprintf(stderr, "malloc failed for blocks\n");
        exit(1);
    }
    memset(m->blocks, 0, L * sizeof(TransformerBlock));

    /* embeddings */
    make_path(path, dir, "wte.bin");
    m->wte = load_mat(path, V, C);

    make_path(path, dir, "wpe.bin");
    m->wpe = load_mat(path, 1024, C);

    /* transformer blocks */
    for (int l = 0; l < L; l++) {
        TransformerBlock *b = &m->blocks[l];

        sprintf(name, "layer_%d_ln1_w.bin", l);
        make_path(path, dir, name);
        b->ln1_g = load_vec(path, C);

        sprintf(name, "layer_%d_ln1_b.bin", l);
        make_path(path, dir, name);
        b->ln1_b = load_vec(path, C);

        sprintf(name, "layer_%d_Wqkv.bin", l);
        make_path(path, dir, name);
        b->Wqkv = load_mat(path, C, 3 * C);

        sprintf(name, "layer_%d_bqkv.bin", l);
        make_path(path, dir, name);
        b->bqkv = load_vec(path, 3 * C);

        sprintf(name, "layer_%d_Wo.bin", l);
        make_path(path, dir, name);
        b->Wo = load_mat(path, C, C);

        sprintf(name, "layer_%d_bo.bin", l);
        make_path(path, dir, name);
        b->bo = load_vec(path, C);

        sprintf(name, "layer_%d_ln2_w.bin", l);
        make_path(path, dir, name);
        b->ln2_g = load_vec(path, C);

        sprintf(name, "layer_%d_ln2_b.bin", l);
        make_path(path, dir, name);
        b->ln2_b = load_vec(path, C);

        sprintf(name, "layer_%d_W1.bin", l);
        make_path(path, dir, name);
        b->W1 = load_mat(path, C, 4 * C);

        sprintf(name, "layer_%d_b1.bin", l);
        make_path(path, dir, name);
        b->b1 = load_vec(path, 4 * C);

        sprintf(name, "layer_%d_W2.bin", l);
        make_path(path, dir, name);
        b->W2 = load_mat(path, 4 * C, C);

        sprintf(name, "layer_%d_b2.bin", l);
        make_path(path, dir, name);
        b->b2 = load_vec(path, C);
    }

    /* final layer norm — FIX: file is lnf_w.bin not lnf_g.bin */
    make_path(path, dir, "lnf_w.bin");
    m->lnf_g = load_vec(path, C);

    make_path(path, dir, "lnf_b.bin");
    m->lnf_b = load_vec(path, C);
}

/* ── free_gpt2 ──────────────────────────────────────────────── */
void free_gpt2(GPT2 *m) {
    if (!m) return;

    free(m->wte);
    free(m->wpe);

    if (m->blocks) {
        for (int l = 0; l < m->n_layers; l++) {
            TransformerBlock *b = &m->blocks[l];
            free(b->ln1_g);  free(b->ln1_b);
            free(b->Wqkv);   free(b->bqkv);
            free(b->Wo);     free(b->bo);
            free(b->ln2_g);  free(b->ln2_b);
            free(b->W1);     free(b->b1);
            free(b->W2);     free(b->b2);
        }
        free(m->blocks);
    }

    free(m->lnf_g);
    free(m->lnf_b);
}
#include "matrix.h"
#include <string.h>

/*
 * Create matrix (uninitialized)
*/
Matrix create_matrix(int rows, int cols) {
    Matrix m;
    m.rows = rows;
    m.cols = cols;

    size_t size = (size_t)rows * cols;
    m.data = (float *)malloc(size * sizeof(float));

    if (m.data == NULL) {
        fprintf(stderr, "ERROR: malloc failed in create_matrix (%d x %d)\n", rows, cols);
        exit(1);
    }

    return m;
}


/*
 * Create zero matrix
*/
Matrix create_zero_matrix(int rows, int cols) {
    Matrix m = create_matrix(rows, cols);

    size_t size = (size_t)rows * cols;
    memset(m.data, 0, size * sizeof(float));

    return m;
}


/*
 * Load matrix from binary file (float32, row-major)
*/
Matrix load_matrix_bin(const char *filename, int rows, int cols) {
    FILE *fp = fopen(filename, "rb");
    if (fp == NULL) {
        fprintf(stderr, "ERROR: cannot open file '%s'\n", filename);
        exit(1);
    }

    Matrix m = create_matrix(rows, cols);

    size_t expected = (size_t)rows * cols;
    size_t read = fread(m.data, sizeof(float), expected, fp);

    if (read != expected) {
        fprintf(stderr,
                "ERROR: fread mismatch in '%s' (expected %zu, got %zu)\n",
                filename, expected, read);
        fclose(fp);
        free(m.data);
        exit(1);
    }

    fclose(fp);
    return m;
}


/*
 * Free matrix
*/
void free_matrix(Matrix *m) {
    if (m == NULL) return;

    if (m->data != NULL) {
        free(m->data);
        m->data = NULL;
    }

    m->rows = 0;
    m->cols = 0;
}


/* 
 * Print matrix (debug)
 * prints first max_elems elements
*/
void print_matrix(const Matrix *m, const char *name, int max_elems) {
    if (m == NULL || m->data == NULL) {
        printf("Matrix %s is NULL\n", name ? name : "(unnamed)");
        return;
    }

    printf("---- Matrix: %s (%d x %d) ----\n",
           name ? name : "(unnamed)",
           m->rows, m->cols);

    int total = m->rows * m->cols;
    int limit = (max_elems < total) ? max_elems : total;

    for (int i = 0; i < limit; i++) {
        printf("%.6f ", m->data[i]);
    }

    if (limit < total) {
        printf("... (%d more)", total - limit);
    }

    printf("\n\n");
}
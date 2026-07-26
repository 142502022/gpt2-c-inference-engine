#ifndef MATRIX_H
#define MATRIX_H

#include <stdio.h>
#include <stdlib.h>

/*  Matrix structure (row-major)    */
typedef struct {
    int rows;
    int cols;
    float *data;
} Matrix;


#define ROWS(m) ((m).rows)
#define COLS(m) ((m).cols)
#define DATA(m) ((m).data)

/* pointer versions */
#define ROWSP(m) ((m)->rows)
#define COLSP(m) ((m)->cols)
#define DATAP(m) ((m)->data)

/* index helper */
#define IDX(i, j, cols) ((i)*(cols) + (j))

/* allocate (uninitialized) */
Matrix create_matrix(int rows, int cols);

/* allocate + zero */
Matrix create_zero_matrix(int rows, int cols);

/* load from binary (float32, row-major) */
Matrix load_matrix_bin(const char *filename, int rows, int cols);

/* free */
void free_matrix(Matrix *m);

/* debug print (first N elements) */
void print_matrix(const Matrix *m, const char *name, int max_elems);

#endif
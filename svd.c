#include <stdio.h>
#include <stdlib.h>
#include <math.h>

#define EPS 1e-10
#define MAX_ITER 100

typedef struct {
    int rows;
    int cols;
    double** data;
} Matrix;

/* ---------------- MATRIX HELPERS ---------------- */

Matrix create_matrix(int rows, int cols)
{
    Matrix m;
    m.rows = rows;
    m.cols = cols;

    m.data = (double**)malloc(rows * sizeof(double*));

    for (int i = 0; i < rows; i++) {
        m.data[i] = (double*)calloc(cols, sizeof(double));
    }

    return m;
}

void free_matrix(Matrix m)
{
    for (int i = 0; i < m.rows; i++) {
        free(m.data[i]);
    }

    free(m.data);
}

void print_matrix(const char* name, Matrix m)
{
    printf("%s =\n", name);

    for (int i = 0; i < m.rows; i++) {

        for (int j = 0; j < m.cols; j++) {
            printf("%10.5f ", m.data[i][j]);
        }

        printf("\n");
    }

    printf("\n");
}

Matrix transpose(Matrix A)
{
    Matrix T = create_matrix(A.cols, A.rows);

    for (int i = 0; i < A.rows; i++) {
        for (int j = 0; j < A.cols; j++) {
            T.data[j][i] = A.data[i][j];
        }
    }

    return T;
}

Matrix multiply(Matrix A, Matrix B)
{
    Matrix C = create_matrix(A.rows, B.cols);

    for (int i = 0; i < A.rows; i++) {

        for (int j = 0; j < B.cols; j++) {

            for (int k = 0; k < A.cols; k++) {
                C.data[i][j] += A.data[i][k] * B.data[k][j];
            }
        }
    }

    return C;
}

double vector_norm(double* v, int n)
{
    double sum = 0.0;

    for (int i = 0; i < n; i++) {
        sum += v[i] * v[i];
    }

    return sqrt(sum);
}

void normalize(double* v, int n)
{
    double norm = vector_norm(v, n);

    if (norm < EPS)
        return;

    for (int i = 0; i < n; i++) {
        v[i] /= norm;
    }
}

/* ---------------- QR DECOMPOSITION (NEW FOR NxN) ---------------- */

void qr_decomposition(Matrix A, Matrix* Q, Matrix* R)
{
    int n = A.rows;

    /*
        Q will store an orthonormal basis (columns)
        R will store projection coefficients (upper triangular)
    */
    *Q = create_matrix(n, n);
    *R = create_matrix(n, n);

    /*
        v = working vector used to build each orthogonal column
        starts as a copy of a column of A
    */
    double* v = (double*)malloc(n * sizeof(double));

    /*
        Loop over each column of A
        We construct Q column-by-column
    */
    for (int j = 0; j < n; j++) {

        /*
            Step 1:
            Copy j-th column of A into v
            This is the vector we will orthogonalize
        */
        for (int i = 0; i < n; i++) {
            v[i] = A.data[i][j];
        }

        /*
            Step 2:
            Subtract projections onto all previously computed Q columns
            This is Gram-Schmidt orthogonalization
        */
        for (int k = 0; k < j; k++) {

            double r = 0.0;

            /*
                Compute projection coefficient:
                r = q_k^T * a_j
                (dot product between Q column k and A column j)
            */
            for (int i = 0; i < n; i++) {
                r += Q->data[i][k] * A.data[i][j];
            }

            /*
                Store projection coefficient in R
                R is upper triangular, so R[k][j]
            */
            R->data[k][j] = r;

            /*
                Remove component of v in direction of Q column k:
                v = v - r * q_k
            */
            for (int i = 0; i < n; i++) {
                v[i] -= r * Q->data[i][k];
            }
        }

        /*
            Step 3:
            Compute magnitude of orthogonalized vector
            This becomes diagonal entry of R
        */
        double norm = vector_norm(v, n);

        R->data[j][j] = norm;

        /*
            Step 4:
            Normalize v to form unit vector
            This becomes column j of Q
        */
        if (norm > EPS) {

            for (int i = 0; i < n; i++) {
                Q->data[i][j] = v[i] / norm;
            }
        }
    }

    /*
        Cleanup temporary working vector
    */
    free(v);
}

/* ---------------- SVD ---------------- */

void svd(Matrix A, Matrix* U, Matrix* S, Matrix* V)
{
    //Step 1: Compute A^T A
    Matrix At = transpose(A);
    Matrix AtA = multiply(At, A);

    print_matrix("A^T A", AtA);

    //Step 2: Eigen decomposition of A^T A (NxN QR method)
    int n = AtA.rows;

    Matrix Ak = AtA;

    *V = create_matrix(n, n);

    for (int i = 0; i < n; i++) {
        V->data[i][i] = 1.0;
    }

    for (int iter = 0; iter < MAX_ITER; iter++) {

        Matrix Q, R;

        qr_decomposition(Ak, &Q, &R);

        Matrix next = multiply(R, Q);
        Matrix Vnext = multiply(*V, Q);

        free_matrix(Ak);
        free_matrix(*V);
        free_matrix(Q);
        free_matrix(R);

        Ak = next;
        *V = Vnext;
    }

    //Step 3: Sigma
    *S = create_matrix(A.rows, A.cols);

    for (int i = 0; i < n; i++) {
        double lambda = Ak.data[i][i];
        double sigma = sqrt(fmax(lambda, 0.0));
        S->data[i][i] = sigma;
    }

    //Step 4: U = A V / sigma
    *U = create_matrix(A.rows, n);

    for (int col = 0; col < n; col++) {

        double sigma = S->data[col][col];

        if (sigma < EPS)
            continue;

        for (int i = 0; i < A.rows; i++) {

            double sum = 0.0;

            for (int j = 0; j < A.cols; j++) {
                sum += A.data[i][j] * V->data[j][col];
            }

            U->data[i][col] = sum / sigma;
        }
    }

    free_matrix(At);
    free_matrix(Ak);
}

int main()
{
    Matrix A = create_matrix(2, 2);

    A.data[0][0] = 3;
    A.data[0][1] = 0;

    A.data[1][0] = 0;
    A.data[1][1] = 2;

    print_matrix("A", A);

    Matrix U, S, V;

    svd(A, &U, &S, &V);

    print_matrix("U", U);
    print_matrix("S", S);
    print_matrix("V", V);

    free_matrix(A);
    free_matrix(U);
    free_matrix(S);
    free_matrix(V);

    return 0;
}
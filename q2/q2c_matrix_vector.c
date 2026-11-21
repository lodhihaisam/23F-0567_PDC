/*
 * Q2C: Parallel Matrix-Vector Multiplication — MPI_Bcast + MPI_Scatter + MPI_Gather
 * PDC Assignment 4 — Roll No: 23F-0567
 *
 * Description:
 *   y = A · x  where A is M×M, x is M×1, y is M×1  (M = 8)
 *   A[i][j] = i + j,  x[i] = i + 1
 *
 *   Root broadcasts x (MPI_Bcast), scatters rows of A (MPI_Scatter).
 *   Each process multiplies its assigned rows by x → local_y.
 *   MPI_Gather collects local_y into full y at root.
 *   Root prints y and verifies against serial computation.
 *
 * Compile : mpicc -o q2c_matrix_vector q2c_matrix_vector.c
 * Run     : mpirun -np 2 ./q2c_matrix_vector
 *           mpirun -np 4 ./q2c_matrix_vector
 */

#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>

#define M 8   /* Matrix and vector dimension */

int main(int argc, char *argv[])
{
    int rank, size;

    /* Initialize MPI environment */
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    if (M % size != 0) {
        if (rank == 0)
            fprintf(stderr, "[ERROR] M=%d must be divisible by p=%d\n", M, size);
        MPI_Finalize();
        return EXIT_FAILURE;
    }

    int rows_per_proc = M / size;    /* rows assigned to each process */

    /* Storage — root initializes A and x */
    int A[M][M];           /* full matrix (root only uses during scatter) */
    int x[M];              /* vector — broadcast to all */
    int y[M];              /* result  — root only */
    int local_A[M][M];     /* each process holds rows_per_proc rows */
    int local_y[M];        /* local result vector */

    /* Root initializes A[i][j] = i+j and x[i] = i+1 */
    if (rank == 0) {
        for (int i = 0; i < M; i++) {
            x[i] = i + 1;
            for (int j = 0; j < M; j++)
                A[i][j] = i + j;
        }
    }

    /* Broadcast the entire vector x to all processes */
    MPI_Bcast(x, M, MPI_INT, 0, MPI_COMM_WORLD);

    /* Scatter rows of A: each process receives rows_per_proc * M integers */
    MPI_Scatter(A,       rows_per_proc * M, MPI_INT,
                local_A, rows_per_proc * M, MPI_INT,
                0, MPI_COMM_WORLD);

    /* Each process multiplies its assigned rows by x */
    for (int i = 0; i < rows_per_proc; i++) {
        local_y[i] = 0;
        for (int j = 0; j < M; j++)
            local_y[i] += local_A[i][j] * x[j];
    }

    /* Gather all local_y results into y at root */
    MPI_Gather(local_y, rows_per_proc, MPI_INT,
               y,       rows_per_proc, MPI_INT,
               0, MPI_COMM_WORLD);

    /* Root prints result and verifies serially */
    if (rank == 0) {
        printf("Matrix-Vector Multiplication y = A·x  (M=%d, p=%d)\n\n", M, size);
        printf("%-10s %-15s %-15s %-10s\n", "Index", "Parallel y[i]", "Serial y[i]", "Match");
        printf("%-10s %-15s %-15s %-10s\n", "-----", "-------------", "-----------", "-----");

        int all_match = 1;
        for (int i = 0; i < M; i++) {
            /* Compute serial result for verification */
            int serial = 0;
            for (int j = 0; j < M; j++)
                serial += A[i][j] * x[j];

            int match = (y[i] == serial);
            if (!match) all_match = 0;
            printf("y[%-6d]  %-15d %-15d %s\n", i, y[i], serial, match ? "OK" : "MISMATCH");
        }
        printf("\nOverall verification: %s\n", all_match ? "PASS" : "FAIL");
    }

    /* Finalize MPI environment */
    MPI_Finalize();
    return EXIT_SUCCESS;
}

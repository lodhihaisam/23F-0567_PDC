/*
 * Q1A: Point-to-Point Message Chain
 * PDC Assignment 4 — Roll No: 23F-0567
 *
 * Description:
 *   Runs with exactly 4 MPI processes in a linear chain:
 *   P0 (x=42) → send → P1 (*2=84) → send → P2 (+10=94) → send → P3 (prints 94)
 *
 * Compile : mpicc -o q1a_chain q1a_chain.c
 * Run     : mpirun -np 4 ./q1a_chain
 */

#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>

int main(int argc, char *argv[])
{
    int rank, size, x;

    /* Initialize the MPI execution environment */
    MPI_Init(&argc, &argv);

    /* Identify this process among all processes */
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);

    /* Get the total number of processes */
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    if (size != 4) {
        if (rank == 0)
            fprintf(stderr, "[ERROR] This program requires exactly 4 processes. Got %d.\n", size);
        MPI_Finalize();
        return EXIT_FAILURE;
    }

    if (rank == 0) {
        /* ── Process 0: Initialize and send ── */
        x = 42;
        printf("Process 0: initialized x = %d, sending to Process 1\n", x);

        /* Blocking send to Process 1, tag=0 */
        MPI_Send(&x, 1, MPI_INT, 1, 0, MPI_COMM_WORLD);

    } else if (rank == 1) {
        /* ── Process 1: Receive, multiply by 2, forward ── */
        /* Blocking receive from Process 0, tag=0 */
        MPI_Recv(&x, 1, MPI_INT, 0, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        printf("Process 1: received %d\n", x);

        x *= 2;   /* 42 * 2 = 84 */
        printf("Process 1: multiplied by 2 → %d, sending to Process 2\n", x);

        /* Blocking send to Process 2, tag=1 */
        MPI_Send(&x, 1, MPI_INT, 2, 1, MPI_COMM_WORLD);

    } else if (rank == 2) {
        /* ── Process 2: Receive, add 10, forward ── */
        /* Blocking receive from Process 1, tag=1 */
        MPI_Recv(&x, 1, MPI_INT, 1, 1, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        printf("Process 2: received %d\n", x);

        x += 10;  /* 84 + 10 = 94 */
        printf("Process 2: added 10 → %d, sending to Process 3\n", x);

        /* Blocking send to Process 3, tag=2 */
        MPI_Send(&x, 1, MPI_INT, 3, 2, MPI_COMM_WORLD);

    } else if (rank == 3) {
        /* ── Process 3: Receive and print final value ── */
        /* Blocking receive from Process 2, tag=2 */
        MPI_Recv(&x, 1, MPI_INT, 2, 2, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        printf("Process 3: final value = %d  (expected 94)\n", x);
    }

    /* Shut down MPI execution environment */
    MPI_Finalize();
    return EXIT_SUCCESS;
}

/*
 * Q1B: Ring Communication — Blocking (Deadlock-Free) & Non-Blocking
 * PDC Assignment 4 — Roll No: 23F-0567
 *
 * Description:
 *   Each process sends its rank to (rank+1)%p and receives from (rank-1+p)%p.
 *   Version 1 — Blocking   : even ranks send first, odd ranks receive first → deadlock-free.
 *   Version 2 — Non-Blocking: MPI_Isend + MPI_Irecv + MPI_Waitall → always safe.
 *
 * Compile : mpicc -o q1b_ring q1b_ring.c
 * Run     : mpirun -np 4 ./q1b_ring
 *           mpirun -np 6 ./q1b_ring
 */

#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>

/* ── Version 1: Blocking ring (deadlock-free via even/odd ordering) ── */
static void ring_blocking(int rank, int size)
{
    int next = (rank + 1) % size;
    int prev = (rank - 1 + size) % size;
    int sent_val = rank;
    int recv_val = -1;

    if (rank % 2 == 0) {
        /* Even ranks: Send first, then receive — breaks cyclic dependency */
        MPI_Send(&sent_val, 1, MPI_INT, next, 10, MPI_COMM_WORLD);
        MPI_Recv(&recv_val, 1, MPI_INT, prev, 10, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
    } else {
        /* Odd ranks: Receive first, then send */
        MPI_Recv(&recv_val, 1, MPI_INT, prev, 10, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        MPI_Send(&sent_val, 1, MPI_INT, next, 10, MPI_COMM_WORLD);
    }

    printf("[Blocking]     Process %d: sent %d to P%d, received %d from P%d\n",
           rank, sent_val, next, recv_val, prev);
}

/* ── Version 2: Non-blocking ring using MPI_Isend / MPI_Irecv ── */
static void ring_nonblocking(int rank, int size)
{
    int next = (rank + 1) % size;
    int prev = (rank - 1 + size) % size;
    int sent_val = rank;
    int recv_val = -1;
    MPI_Request reqs[2];

    /* Post non-blocking send to next process, tag=20 */
    MPI_Isend(&sent_val, 1, MPI_INT, next, 20, MPI_COMM_WORLD, &reqs[0]);

    /* Post non-blocking receive from prev process, tag=20 */
    MPI_Irecv(&recv_val, 1, MPI_INT, prev, 20, MPI_COMM_WORLD, &reqs[1]);

    /* Wait for both send and receive to complete */
    MPI_Waitall(2, reqs, MPI_STATUSES_IGNORE);

    printf("[Non-Blocking] Process %d: sent %d to P%d, received %d from P%d\n",
           rank, sent_val, next, recv_val, prev);
}

int main(int argc, char *argv[])
{
    int rank, size;

    /* Initialize MPI environment */
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    /* ── Run Version 1: Blocking ── */
    MPI_Barrier(MPI_COMM_WORLD);  /* Synchronize all processes */
    if (rank == 0)
        printf("\n=== Blocking Ring (p=%d) ===\n", size);
    MPI_Barrier(MPI_COMM_WORLD);

    ring_blocking(rank, size);

    /* ── Run Version 2: Non-Blocking ── */
    MPI_Barrier(MPI_COMM_WORLD);
    if (rank == 0)
        printf("\n=== Non-Blocking Ring (p=%d) ===\n", size);
    MPI_Barrier(MPI_COMM_WORLD);

    ring_nonblocking(rank, size);

    /* Finalize MPI environment */
    MPI_Finalize();
    return EXIT_SUCCESS;
}

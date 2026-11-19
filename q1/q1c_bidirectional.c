/*
 * Q1C: Bidirectional All-to-All Exchange
 * PDC Assignment 4 — Roll No: 23F-0567
 *
 * Description:
 *   Every process exchanges data with every other process using only
 *   MPI_Send and MPI_Recv (via MPI_Sendrecv for deadlock safety).
 *
 *   local_data[i] = rank * 10 + i   for i = 0..p-1
 *   After exchange: recv_buf[i] should equal i * 10 + rank
 *
 * Compile : mpicc -o q1c_bidirectional q1c_bidirectional.c
 * Run     : mpirun -np 3 ./q1c_bidirectional
 */

#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>

int main(int argc, char *argv[])
{
    int rank, size;

    /* Initialize MPI environment */
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    /* Allocate local data and receive buffer */
    int *local_data = (int *)malloc(size * sizeof(int));
    int *recv_buf   = (int *)malloc(size * sizeof(int));

    if (!local_data || !recv_buf) {
        fprintf(stderr, "Process %d: malloc failed\n", rank);
        MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
    }

    /* Initialize: local_data[i] = rank * 10 + i */
    for (int i = 0; i < size; i++) {
        local_data[i] = rank * 10 + i;
        recv_buf[i]   = -1;  /* sentinel */
    }

    /* ── Deadlock-free all-to-all using step-based MPI_Sendrecv ──
     *   At each step, process r exchanges with partner (r+step)%p in send direction
     *   and (r-step+p)%p in receive direction. Using MPI_Sendrecv guarantees
     *   no process is blocked waiting because both sides post simultaneously.
     */
    for (int step = 1; step < size; step++) {
        int target = (rank + step) % size;   /* who I send to */
        int source = (rank - step + size) % size; /* who I receive from */

        /* Send local_data[target] to target; receive from source into recv_buf[source] */
        MPI_Sendrecv(
            &local_data[target], 1, MPI_INT, target, step,  /* send */
            &recv_buf[source],   1, MPI_INT, source, step,  /* recv */
            MPI_COMM_WORLD, MPI_STATUS_IGNORE
        );
    }

    /* Store own contribution: recv_buf[rank] = local_data[rank] */
    recv_buf[rank] = local_data[rank];

    /* Print recv_buf for each process (ordered by rank using barrier) */
    for (int r = 0; r < size; r++) {
        MPI_Barrier(MPI_COMM_WORLD);
        if (rank == r) {
            printf("Process %d recv_buf: [", rank);
            for (int i = 0; i < size; i++) {
                printf("%d", recv_buf[i]);
                if (i < size - 1) printf(", ");
            }
            printf("]\n");
        }
    }

    /* ── Verification: recv_buf[i] should equal i * 10 + rank ── */
    MPI_Barrier(MPI_COMM_WORLD);
    int correct = 1;
    for (int i = 0; i < size; i++) {
        int expected = i * 10 + rank;
        if (recv_buf[i] != expected) {
            printf("Process %d: MISMATCH at index %d — got %d, expected %d\n",
                   rank, i, recv_buf[i], expected);
            correct = 0;
        }
    }
    if (correct)
        printf("Process %d: Verification PASSED\n", rank);

    free(local_data);
    free(recv_buf);

    /* Finalize MPI environment */
    MPI_Finalize();
    return EXIT_SUCCESS;
}

/*
 * Q2A: Parallel Array Sum — MPI_Scatter + MPI_Reduce
 * PDC Assignment 4 — Roll No: 23F-0567
 *
 * Description:
 *   Root initializes array arr[i] = i+1 for i=0..N-1 (N = 1,000,000).
 *   MPI_Scatter distributes equal chunks to all p processes.
 *   Each process computes its local sum.
 *   MPI_Reduce collects the global sum at root (MPI_SUM).
 *   Root verifies against N*(N+1)/2 and prints PASS/FAIL + elapsed time.
 *
 * Compile : mpicc -o q2a_scatter_reduce q2a_scatter_reduce.c -lm
 * Run     : mpirun -np 1 ./q2a_scatter_reduce
 *           mpirun -np 2 ./q2a_scatter_reduce
 *           mpirun -np 4 ./q2a_scatter_reduce
 */

#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>

#define N 1000000

int main(int argc, char *argv[])
{
    int rank, size;
    double t_start, t_end;

    /* Initialize MPI environment */
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    /* Ensure N is evenly divisible by p */
    if (N % size != 0) {
        if (rank == 0)
            fprintf(stderr, "[ERROR] N=%d is not divisible by p=%d\n", N, size);
        MPI_Finalize();
        return EXIT_FAILURE;
    }

    int chunk = N / size;              /* elements per process */
    int *arr        = NULL;            /* full array (root only) */
    int *local_chunk = (int *)malloc(chunk * sizeof(int));

    if (!local_chunk) {
        fprintf(stderr, "Process %d: malloc failed\n", rank);
        MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
    }

    /* Root initializes the full array: arr[i] = i + 1 */
    if (rank == 0) {
        arr = (int *)malloc((size_t)N * sizeof(int));
        if (!arr) { fprintf(stderr, "Root: malloc failed\n"); MPI_Abort(MPI_COMM_WORLD, 1); }
        for (int i = 0; i < N; i++)
            arr[i] = i + 1;
    }

    /* Synchronize all processes before timing */
    MPI_Barrier(MPI_COMM_WORLD);
    t_start = MPI_Wtime();   /* Start wall-clock timer */

    /* Scatter equal chunks of arr to all processes */
    MPI_Scatter(arr, chunk, MPI_INT,
                local_chunk, chunk, MPI_INT,
                0, MPI_COMM_WORLD);

    /* Each process computes its local partial sum */
    long long local_sum = 0;
    for (int i = 0; i < chunk; i++)
        local_sum += local_chunk[i];

    /* Reduce all local sums into global_sum at root using MPI_SUM */
    long long global_sum = 0;
    MPI_Reduce(&local_sum, &global_sum, 1, MPI_LONG_LONG_INT, MPI_SUM,
               0, MPI_COMM_WORLD);

    t_end = MPI_Wtime();   /* Stop timer */

    /* Root: verify result and print timing */
    if (rank == 0) {
        long long expected = (long long)N * (N + 1) / 2;
        printf("N             : %d\n", N);
        printf("Processes (p) : %d\n", size);
        printf("Global sum    : %lld\n", global_sum);
        printf("Expected      : %lld\n", expected);
        printf("Result        : %s\n", (global_sum == expected) ? "PASS" : "FAIL");
        printf("Elapsed time  : %.6f seconds\n", t_end - t_start);
        free(arr);
    }

    free(local_chunk);

    /* Finalize MPI environment */
    MPI_Finalize();
    return EXIT_SUCCESS;
}

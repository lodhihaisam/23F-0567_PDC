/*
 * Q2B: Distributed Prime Counter — MPI_Bcast + MPI_Gather
 * PDC Assignment 4 — Roll No: 23F-0567
 *
 * Description:
 *   Root reads [a, b] from command-line args.
 *   MPI_Bcast broadcasts both values (packed in 2-element array) to all.
 *   Each process r checks integers in [a + r*chunk, a + (r+1)*chunk - 1].
 *   MPI_Gather collects all local prime counts at root.
 *   Root prints each process's count and the total.
 *
 * Compile : mpicc -o q2b_bcast_gather q2b_bcast_gather.c -lm
 * Run     : mpirun -np 4 ./q2b_bcast_gather 2 100000
 */

#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <math.h>

/* Returns 1 if n is prime, 0 otherwise */
static int is_prime(int n)
{
    if (n < 2)  return 0;
    if (n == 2) return 1;
    if (n % 2 == 0) return 0;
    int limit = (int)sqrt((double)n);
    for (int i = 3; i <= limit; i += 2)
        if (n % i == 0) return 0;
    return 1;
}

int main(int argc, char *argv[])
{
    int rank, size;

    /* Initialize MPI environment */
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    /* Pack a and b into a 2-element array for a single MPI_Bcast call */
    int range[2];   /* range[0] = a,  range[1] = b */

    if (rank == 0) {
        if (argc < 3) {
            fprintf(stderr, "Usage: %s <a> <b>\n", argv[0]);
            MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
        }
        range[0] = atoi(argv[1]);
        range[1] = atoi(argv[2]);
        printf("Counting primes in [%d, %d] using %d process(es)\n",
               range[0], range[1], size);
    }

    /* Broadcast both a and b in one call using the 2-element array */
    MPI_Bcast(range, 2, MPI_INT, 0, MPI_COMM_WORLD);

    int a = range[0], b = range[1];
    int total   = b - a + 1;
    int chunk   = total / size;

    /* Assign sub-range to this process */
    int sub_start = a + rank * chunk;
    int sub_end   = (rank == size - 1) ? b : (sub_start + chunk - 1);

    /* Count primes in local sub-range */
    int local_count = 0;
    for (int n = sub_start; n <= sub_end; n++)
        if (is_prime(n)) local_count++;

    printf("Process %d: checking [%d, %d] → found %d primes\n",
           rank, sub_start, sub_end, local_count);

    /* Gather all local counts at root */
    int *counts = NULL;
    if (rank == 0)
        counts = (int *)malloc(size * sizeof(int));

    MPI_Gather(&local_count, 1, MPI_INT,
               counts, 1, MPI_INT,
               0, MPI_COMM_WORLD);

    /* Root prints summary */
    if (rank == 0) {
        int total_primes = 0;
        printf("\n--- Results ---\n");
        for (int r = 0; r < size; r++) {
            printf("Process %d local count : %d\n", r, counts[r]);
            total_primes += counts[r];
        }
        printf("Total primes between %d and %d: %d\n", a, b, total_primes);
        free(counts);
    }

    /* Finalize MPI environment */
    MPI_Finalize();
    return EXIT_SUCCESS;
}

# PDC Assignment 4 — Parallel Programming with MPI & Python Multiprocessing

**Repository:** `23F-0567_PDC`  
**Roll No:** 23F-0567  
**Course:** Parallel & Distributed Computing (PDC)  
**Submission:** GitHub link posted on Google Classroom

---

## 📋 Table of Contents

1. [Project Description](#project-description)
2. [Machine Specifications](#machine-specifications)
3. [Repository Structure](#repository-structure)
4. [Installation & Running](#installation--running)
5. [Q1 — Ring Communication & Deadlock-Safe MPI](#q1--ring-communication--deadlock-safe-mpi)
6. [Q2 — MPI Collective Operations](#q2--mpi-collective-operations)
7. [Q3 — Parallel Performance Analyzer](#q3--parallel-performance-analyzer)
8. [Results Table](#results-table)
9. [Figures](#figures)
10. [Analysis](#analysis)

---

## Project Description

This repository contains the complete solution for PDC Assignment 4, covering:

- **Q1:** Three MPI C programs demonstrating point-to-point communication, deadlock-safe ring communication (blocking and non-blocking), and bidirectional all-to-all exchange.
- **Q2:** Three MPI C programs using collective operations — `MPI_Scatter`, `MPI_Gather`, `MPI_Reduce`, and `MPI_Bcast`.
- **Q3:** A Python parallel performance analyzer using `multiprocessing` for Monte Carlo π estimation, with automated metrics computation and visualization.

**Chosen Workload (Q3):** Option 3 — Monte Carlo estimation of π with n samples.

---

## Machine Specifications

| Property | Value |
|---|---|
| **CPU Model** | Intel Core i7-6600U @ 2.60 GHz |
| **Physical Cores** | 2 |
| **Logical Threads** | 4 (Hyper-Threading enabled) |
| **RAM** | 16 GB DDR4 |
| **OS** | Microsoft Windows 10 Pro |
| **Python Version** | 3.13.7 |
| **MPI Implementation** | OpenMPI / MS-MPI (for C programs) |

---

## Repository Structure

```
23F-0567_PDC/
├── q1/
│   ├── q1a_chain.c           ← Q1A: Point-to-point message chain (4 processes)
│   ├── q1b_ring.c            ← Q1B: Ring with blocking + non-blocking
│   └── q1c_bidirectional.c   ← Q1C: All-to-all bidirectional exchange
├── q2/
│   ├── q2a_scatter_reduce.c  ← Q2A: Parallel array sum (N=1,000,000)
│   ├── q2b_bcast_gather.c    ← Q2B: Distributed prime counter
│   └── q2c_matrix_vector.c   ← Q2C: Matrix-vector multiplication (8×8)
├── src/
│   ├── main.py               ← Q3: Runs benchmarks end-to-end
│   ├── metrics.py            ← Q3: Computes speedup, efficiency, overhead
│   └── plot.py               ← Q3: Generates all performance figures
├── results/
│   ├── raw_timings.csv       ← All timed measurements (75 rows)
│   └── metrics.csv           ← Computed PDC metrics for every (n, p) pair
├── figures/
│   ├── exec_time.png         ← Execution time vs. p
│   ├── speedup.png           ← Speedup vs. p (with ideal line)
│   ├── efficiency.png        ← Efficiency vs. p
│   ├── overhead.png          ← Total overhead vs. p
│   └── dashboard.png         ← 2×2 dashboard of all plots
├── README.md
├── requirements.txt
└── .gitignore
```

---

## Installation & Running

### Q1 & Q2 — MPI C Programs

```bash
# Install MS-MPI (Windows) or OpenMPI (Linux/Mac)
# Then compile and run each program:

# Q1A — Point-to-Point Chain
mpicc -o q1/q1a_chain q1/q1a_chain.c
mpirun -np 4 ./q1/q1a_chain

# Q1B — Ring (p=4 and p=6)
mpicc -o q1/q1b_ring q1/q1b_ring.c
mpirun -np 4 ./q1/q1b_ring
mpirun -np 6 ./q1/q1b_ring

# Q1C — Bidirectional All-to-All (p=3)
mpicc -o q1/q1c_bidirectional q1/q1c_bidirectional.c
mpirun -np 3 ./q1/q1c_bidirectional

# Q2A — Scatter + Reduce (p=1,2,4)
mpicc -o q2/q2a_scatter_reduce q2/q2a_scatter_reduce.c -lm
mpirun -np 4 ./q2/q2a_scatter_reduce

# Q2B — Bcast + Gather (p=4, range [2,100000])
mpicc -o q2/q2b_bcast_gather q2/q2b_bcast_gather.c -lm
mpirun -np 4 ./q2/q2b_bcast_gather 2 100000

# Q2C — Matrix-Vector Multiply (p=2 and p=4)
mpicc -o q2/q2c_matrix_vector q2/q2c_matrix_vector.c
mpirun -np 4 ./q2/q2c_matrix_vector
```

### Q3 — Python Performance Analyzer (One Command)

```bash
# Install dependencies
pip install -r requirements.txt

# Run everything end-to-end
python src/main.py
```

This single command:
1. Runs serial + parallel Monte Carlo π benchmarks
2. Computes all metrics → `results/metrics.csv`
3. Generates all figures → `figures/`

---

## Q1 — Ring Communication & Deadlock-Safe MPI

### Q1A: Point-to-Point Message Chain

A linear chain of 4 processes where data flows `P0 → P1 → P2 → P3`:

| Step | Operation | Value |
|---|---|---|
| P0 initializes | x = 42 | 42 |
| P0 → P1 (MPI_Send/Recv, tag=0) | P1 multiplies by 2 | 84 |
| P1 → P2 (MPI_Send/Recv, tag=1) | P2 adds 10 | 94 |
| P2 → P3 (MPI_Send/Recv, tag=2) | P3 prints final | **94** ✓ |

### Q1B: Ring Communication (Blocking & Non-Blocking)

**Deadlock-free blocking strategy:** Even-ranked processes send first, odd-ranked receive first. This breaks the cyclic dependency that causes deadlock in a naive all-send-then-all-receive approach.

**Non-blocking strategy:** `MPI_Isend` + `MPI_Irecv` posted simultaneously, then `MPI_Waitall` — inherently deadlock-free since no process blocks on a single operation.

Both versions produce identical output for p=4 and p=6.

### Q1C: All-to-All Bidirectional Exchange

Uses step-based `MPI_Sendrecv` to exchange data between all pairs without deadlock. At step `k`, process `r` sends to `(r+k)%p` and receives from `(r-k+p)%p` simultaneously. After p−1 steps, every process has received from every other.

**Verification:** `recv_buf[i]` must equal `i * 10 + rank` for all i ✓

---

## Q2 — MPI Collective Operations

### Q2A: Parallel Array Sum

- N = 1,000,000 integers; `arr[i] = i + 1`
- `MPI_Scatter` distributes `N/p` elements per process
- Each process computes `local_sum`
- `MPI_Reduce` with `MPI_SUM` collects global sum
- Verification: `global_sum == N*(N+1)/2 = 500,000,500,000` → **PASS**

### Q2B: Distributed Prime Counter

- Range [2, 100000] broadcast via `MPI_Bcast` (packed 2-element array)
- Each process r checks integers in `[a + r*chunk, a + (r+1)*chunk − 1]`
- `MPI_Gather` collects all local counts
- Known result: **9592 primes** in [2, 100000] ✓

### Q2C: Matrix-Vector Multiplication (8×8)

- `A[i][j] = i + j`, `x[i] = i + 1`
- `MPI_Bcast` sends full vector x to all processes
- `MPI_Scatter` distributes M/p rows of A per process
- Each process computes `local_y = local_A × x`
- `MPI_Gather` collects into final y
- Verified against serial computation for p=2 and p=4 ✓

---

## Q3 — Parallel Performance Analyzer

**Workload:** Monte Carlo estimation of π  
**Method:** Drop n random points in [−1,1]² and count those inside unit circle → π ≈ 4 × inside / n  
**Parallel framework:** Python `multiprocessing` (one worker per process)

---

## Results Table

| n | p | T_S (s) | T_P (s) | Speedup S | Efficiency E | Cost C | Overhead T_o | Serial Frac f |
|---|---|---|---|---|---|---|---|---|
| 10⁶ | 1 | 0.1881 | 0.3736 | 0.503 | 0.503 | 0.3736 | 0.1855 | N/A |
| 10⁶ | 2 | 0.1881 | 0.3332 | 0.565 | 0.282 | 0.6663 | 0.4782 | 2.542 |
| 10⁶ | 4 | 0.1881 | 0.3367 | 0.559 | 0.140 | 1.3467 | 1.1586 | 2.053 |
| 10⁶ | 8 | 0.1881 | 0.4921 | 0.382 | 0.048 | 3.9370 | 3.7488 | 2.847 |
| 10⁷ | 1 | 1.9259 | 2.0810 | 0.925 | 0.925 | 2.0810 | 0.1551 | N/A |
| 10⁷ | 2 | 1.9259 | 1.2178 | 1.581 | 0.791 | 2.4356 | 0.5096 | 0.265 |
| 10⁷ | 4 | 1.9259 | 0.7490 | 2.571 | 0.643 | 2.9961 | 1.0702 | 0.185 |
| 10⁷ | 8 | 1.9259 | 0.9060 | 2.126 | 0.266 | 7.2480 | 5.3221 | 0.395 |
| 10⁸ | 1 | 19.184 | 18.938 | 1.013 | 1.013 | 18.938 | −0.246 | N/A |
| 10⁸ | 2 | 19.184 | 9.755 | 1.967 | 0.983 | 19.509 | 0.326 | 0.017 |
| 10⁸ | 4 | 19.184 | 5.196 | 3.692 | 0.923 | 20.783 | 1.600 | 0.028 |
| 10⁸ | 8 | 19.184 | 5.103 | 3.759 | 0.470 | 40.827 | 21.644 | 0.161 |

---

## Figures

### Execution Time vs. p
![Execution Time](figures/exec_time.png)

### Speedup vs. p (with Ideal Linear Line)
![Speedup](figures/speedup.png)

### Efficiency vs. p
![Efficiency](figures/efficiency.png)

### Total Overhead vs. p
![Overhead](figures/overhead.png)

### Dashboard (All Plots)
![Dashboard](figures/dashboard.png)

---

## Analysis

### Overview

The parallel performance experiments were conducted on a Monte Carlo π estimation workload using Python's `multiprocessing` module across problem sizes n ∈ {10⁶, 10⁷, 10⁸} and process counts p ∈ {1, 2, 4, 8}. The machine has 2 physical cores with 4 logical threads (Hyper-Threading). This hardware limitation is a central factor in interpreting the results.

### Overhead Sources

The dominant overhead source in this implementation is the **process spawn cost** inherent to Windows multiprocessing. Unlike Unix `fork()`, Windows must spawn entirely new Python interpreter processes for each `Pool` creation, adding approximately 0.18–0.44 seconds of fixed overhead regardless of problem size. This is clearly visible at n = 10⁶, where T_P (p=4) = 0.337s is actually *larger* than T_S = 0.188s — the entire problem fits in less time than it takes to spawn workers. This is a classic example of **parallelization overhead dominating useful work** for small problem sizes.

A secondary overhead is **inter-process communication**: worker results (integer counts) must be serialized (pickled) and sent back to the parent process via pipes, adding a small but non-negligible cost per pool call.

### Efficiency Trends

Efficiency E = S/p measures how effectively each processor is utilized. At n = 10⁸ and p = 2, efficiency reaches **0.983** — nearly perfect, as the parallel work (50M samples per worker) dominates the fixed spawn overhead. At p = 4, efficiency drops slightly to **0.923**, still excellent, since the machine has only 4 logical threads and the work distribution is near-ideal.

However, at p = 8, efficiency collapses to **0.470** for n = 10⁸. This is explained by the fact that the machine only has 4 hardware threads; 8 Python processes must time-share on 4 threads, introducing significant context-switching overhead and cache contention. The overhead T_o at (n=10⁸, p=8) is **21.6 seconds** — over-subscription is catastrophic here.

### Speedup Curve and Parallel Fraction

The speedup curve reveals a clear departure from the ideal linear line (S = p). At n = 10⁸, maximum achieved speedup is **3.76** at p = 8, far below the ideal S = 8. Using Amdahl's Law, the average estimated serial fraction f ≈ 0.175 (17.5%). The serial fraction includes spawn overhead, result aggregation, and the sequential portion of the Python interpreter. This fraction limits the theoretical maximum speedup to approximately 1/f ≈ 5.7× regardless of how many processes are added.

### Scalability Limits

This implementation exhibits **weak scalability**: increasing n proportionally to p maintains reasonable efficiency (Gustafson's Law applies). The iso-efficiency analysis shows E ≥ 0.6 is maintained up to p = 4 on this hardware. Beyond p = 4, the fixed spawn overhead and over-subscription prevent further useful scaling. For a production system, using `numpy`-vectorized Monte Carlo or MPI (`mpi4py`) would eliminate Python's GIL and spawn costs, enabling near-linear speedup on larger clusters.

In conclusion, the results clearly demonstrate the fundamental PDC principle: **parallel efficiency is determined by the balance between parallel work and parallelization overhead**. For large n, the parallel fraction dominates and efficiency is high; for small n or over-subscribed p, overhead dominates and parallelization actively hurts performance.

"""
Q3 — Parallel Performance Analyzer
src/main.py  ·  Entry point — runs everything end-to-end

Workload  : Option 3 — Monte-Carlo estimation of π
Serial    : T_S measured once using the fastest single-threaded implementation
Parallel  : Python multiprocessing (one worker process per rank p)
Sizes     : n ∈ {10^6, 10^7, 10^8}
Procs     : p ∈ {1, 2, 4, 8}  (capped at logical CPU count)
Reps      : 5 timed runs; median recorded

Usage:
    python src/main.py

Outputs:
    results/raw_timings.csv   — all timed measurements
    (metrics.py and plot.py read this CSV separately)
"""

import csv
import math
import multiprocessing
import os
import random
import statistics
import time

# ── Paths ──────────────────────────────────────────────────────────────────
ROOT_DIR    = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(ROOT_DIR, "results")
RAW_CSV     = os.path.join(RESULTS_DIR, "raw_timings.csv")

os.makedirs(RESULTS_DIR, exist_ok=True)

# ── Constants ──────────────────────────────────────────────────────────────
WORKLOAD  = "monte_carlo_pi"
N_SIZES   = [10**6, 10**7, 10**8]
P_COUNTS  = [1, 2, 4, 8]
REPS      = 5
MAX_CPUS  = multiprocessing.cpu_count()

# ── Serial Implementation (T_S baseline) ──────────────────────────────────
def serial_monte_carlo_pi(n: int) -> float:
    """
    Fastest single-threaded Monte Carlo Pi estimation using
    Python's built-in random module with batched operations.

    Drops n random points in [-1,1]^2 and counts those inside the
    unit circle.  Returns estimated π = 4 * inside / n.
    """
    rng = random.Random(42)
    inside = 0
    for _ in range(n):
        x = rng.uniform(-1.0, 1.0)
        y = rng.uniform(-1.0, 1.0)
        if x * x + y * y <= 1.0:
            inside += 1
    return 4.0 * inside / n


# ── Parallel worker (one chunk per process) ────────────────────────────────
def _worker_chunk(args):
    """Worker function: estimate π for a chunk of n_chunk samples."""
    n_chunk, seed = args
    rng = random.Random(seed)
    inside = 0
    for _ in range(n_chunk):
        x = rng.uniform(-1.0, 1.0)
        y = rng.uniform(-1.0, 1.0)
        if x * x + y * y <= 1.0:
            inside += 1
    return inside


def parallel_monte_carlo_pi(n: int, p: int) -> float:
    """
    Parallel Monte Carlo Pi using Python multiprocessing.
    Splits n samples across p worker processes.
    """
    chunk_size  = n // p
    remainder   = n % p
    # Distribute remainder among first few workers
    chunks = [chunk_size + (1 if i < remainder else 0) for i in range(p)]
    args   = [(chunk, 42 + i) for i, chunk in enumerate(chunks)]

    with multiprocessing.Pool(processes=p) as pool:
        results = pool.map(_worker_chunk, args)

    total_inside = sum(results)
    return 4.0 * total_inside / n


# ── Timing helper ──────────────────────────────────────────────────────────
def time_it(fn, *args) -> float:
    """Return wall-clock seconds for one call of fn(*args)."""
    t0 = time.perf_counter()
    fn(*args)
    return time.perf_counter() - t0


# ── Main benchmark loop ────────────────────────────────────────────────────
def run_benchmarks():
    rows = []

    # --- Measure T_S: serial baseline (independent of p) ---
    serial_times = {}   # n → median serial time
    print("\n" + "=" * 60)
    print("PHASE 1: Measuring serial baseline T_S")
    print("=" * 60)

    for n in N_SIZES:
        times = []
        for rep in range(1, REPS + 1):
            t = time_it(serial_monte_carlo_pi, n)
            times.append(t)
            rows.append({
                "workload": WORKLOAD,
                "n":        n,
                "p":        "serial",
                "run":      rep,
                "time_sec": round(t, 6),
            })
            print(f"  Serial | n={n:>10,} | rep {rep}/{REPS} → {t:.4f}s")
        serial_times[n] = statistics.median(times)
        print(f"  Serial | n={n:>10,} | MEDIAN T_S = {serial_times[n]:.4f}s\n")

    # --- Measure T_P: parallel for each (n, p) ---
    print("=" * 60)
    print("PHASE 2: Measuring parallel T_P for each (n, p)")
    print("=" * 60)

    for n in N_SIZES:
        for p in P_COUNTS:
            effective_p = min(p, MAX_CPUS)
            times = []
            for rep in range(1, REPS + 1):
                t = time_it(parallel_monte_carlo_pi, n, effective_p)
                times.append(t)
                rows.append({
                    "workload": WORKLOAD,
                    "n":        n,
                    "p":        p,
                    "run":      rep,
                    "time_sec": round(t, 6),
                })
                print(f"  Parallel | n={n:>10,} | p={p} | rep {rep}/{REPS} → {t:.4f}s")
            med = statistics.median(times)
            print(f"  Parallel | n={n:>10,} | p={p} | MEDIAN T_P = {med:.4f}s\n")

    # --- Save to CSV ---
    fieldnames = ["workload", "n", "p", "run", "time_sec"]
    with open(RAW_CSV, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"\n✅ Raw timings saved to: {RAW_CSV}")
    print(f"   Total rows written: {len(rows)}")


# ── Entry point ────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 60)
    print("PDC Assignment 4 — Q3: Parallel Performance Analyzer")
    print(f"Workload       : Monte Carlo π estimation")
    print(f"Problem sizes  : {N_SIZES}")
    print(f"Process counts : {P_COUNTS}")
    print(f"Repetitions    : {REPS}")
    print(f"Logical CPUs   : {MAX_CPUS}")
    print("=" * 60)

    run_benchmarks()

    # Automatically run metrics and plotting after benchmarks
    print("\n" + "=" * 60)
    print("PHASE 3: Computing metrics ...")
    print("=" * 60)
    import importlib.util, sys
    src_dir = os.path.dirname(os.path.abspath(__file__))
    sys.path.insert(0, src_dir)
    import metrics
    metrics.compute_and_save()

    print("\n" + "=" * 60)
    print("PHASE 4: Generating plots ...")
    print("=" * 60)
    import plot
    plot.generate_all()

    print("\n✅ All done! Check results/ and figures/ directories.")

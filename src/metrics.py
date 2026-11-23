"""
Q3 — Parallel Performance Analyzer
src/metrics.py  ·  Reads raw_timings.csv and computes all PDC metrics

Metrics computed for every (n, p) pair:
  Speedup         S   = T_S / T_P
  Efficiency      E   = S / p
  Cost            C   = p × T_P
  Total Overhead  T_o = p × T_P − T_S
  Serial Fraction f   = (1/S − 1/p) / (1 − 1/p)   [Amdahl]

Outputs:
  results/metrics.csv   — all computed metrics
  terminal              — formatted table

Bonus: estimates the minimum n needed to maintain E ≥ 0.6 as p doubles,
       using Amdahl's Law to find the iso-efficiency condition.
"""

import csv
import os
import statistics

# ── Paths ──────────────────────────────────────────────────────────────────
ROOT_DIR     = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR  = os.path.join(ROOT_DIR, "results")
RAW_CSV      = os.path.join(RESULTS_DIR, "raw_timings.csv")
METRICS_CSV  = os.path.join(RESULTS_DIR, "metrics.csv")


# ── Metric functions ───────────────────────────────────────────────────────

def speedup(T_S: float, T_P: float) -> float:
    """S = T_S / T_P  — ratio of best serial time to parallel time."""
    return T_S / T_P if T_P > 0 else float("inf")


def efficiency(S: float, p: int) -> float:
    """E = S / p  — fraction of time each processor is usefully busy."""
    return S / p if p > 0 else 0.0


def cost(p: int, T_P: float) -> float:
    """C = p × T_P  — total processor-time consumed."""
    return p * T_P


def total_overhead(p: int, T_P: float, T_S: float) -> float:
    """T_o = p × T_P − T_S  — wasted processor-time due to parallelism."""
    return p * T_P - T_S


def serial_fraction(S: float, p: int) -> float:
    """
    f = (1/S − 1/p) / (1 − 1/p)   [Amdahl's Law]
    Estimates the inherently serial fraction of the program.
    Returns None if computation is undefined (p == 1).
    """
    if p <= 1:
        return None
    return (1.0 / S - 1.0 / p) / (1.0 - 1.0 / p)


# ── Load raw timings ───────────────────────────────────────────────────────

def load_raw_timings(path: str):
    """
    Returns:
        serial_medians  : {n: median_T_S}
        parallel_medians: {(n, p): median_T_P}
    """
    rows = []
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)

    # Group times by (n, p)
    groups: dict = {}
    for row in rows:
        n   = int(row["n"])
        p   = row["p"]
        t   = float(row["time_sec"])
        key = (n, p)
        groups.setdefault(key, []).append(t)

    serial_medians   = {}
    parallel_medians = {}

    for (n, p), times in groups.items():
        med = statistics.median(times)
        if p == "serial":
            serial_medians[n] = med
        else:
            parallel_medians[(n, int(p))] = med

    return serial_medians, parallel_medians


# ── Compute and save ───────────────────────────────────────────────────────

def compute_and_save():
    if not os.path.exists(RAW_CSV):
        print(f"[ERROR] {RAW_CSV} not found. Run main.py first.")
        return

    serial_med, parallel_med = load_raw_timings(RAW_CSV)

    metric_rows = []

    # Gather all unique (n, p) pairs from parallel data
    for (n, p), T_P in sorted(parallel_med.items()):
        T_S = serial_med.get(n)
        if T_S is None:
            print(f"[WARN] No serial time for n={n}, skipping.")
            continue

        S   = speedup(T_S, T_P)
        E   = efficiency(S, p)
        C   = cost(p, T_P)
        T_o = total_overhead(p, T_P, T_S)
        f   = serial_fraction(S, p)

        metric_rows.append({
            "workload":        "monte_carlo_pi",
            "n":               n,
            "p":               p,
            "T_S":             round(T_S,  6),
            "T_P":             round(T_P,  6),
            "Speedup_S":       round(S,    4),
            "Efficiency_E":    round(E,    4),
            "Cost_C":          round(C,    4),
            "Overhead_T_o":    round(T_o,  4),
            "Serial_Frac_f":   round(f, 4) if f is not None else "N/A",
        })

    # Save metrics CSV
    fieldnames = ["workload", "n", "p", "T_S", "T_P",
                  "Speedup_S", "Efficiency_E", "Cost_C",
                  "Overhead_T_o", "Serial_Frac_f"]
    with open(METRICS_CSV, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(metric_rows)

    print(f"✅ Metrics saved to: {METRICS_CSV}")

    # Print formatted table
    _print_table(metric_rows)

    # Bonus: iso-efficiency estimate
    _iso_efficiency_estimate(serial_med, parallel_med)


# ── Pretty-print table ─────────────────────────────────────────────────────

def _print_table(rows):
    hdr = f"{'n':>10} {'p':>4} {'T_S':>8} {'T_P':>8} {'S':>7} {'E':>7} {'C':>8} {'T_o':>8} {'f':>7}"
    sep = "-" * len(hdr)
    print("\n" + sep)
    print("  PERFORMANCE METRICS TABLE")
    print(sep)
    print(hdr)
    print(sep)
    for r in rows:
        f_str = f"{r['Serial_Frac_f']:>7}" if r["Serial_Frac_f"] != "N/A" else f"{'N/A':>7}"
        print(f"{r['n']:>10} {r['p']:>4} {r['T_S']:>8.4f} {r['T_P']:>8.4f} "
              f"{r['Speedup_S']:>7.3f} {r['Efficiency_E']:>7.3f} "
              f"{r['Cost_C']:>8.4f} {r['Overhead_T_o']:>8.4f} {f_str}")
    print(sep + "\n")


# ── Bonus: iso-efficiency ──────────────────────────────────────────────────

def _iso_efficiency_estimate(serial_med, parallel_med):
    """
    Bonus: estimate the minimum problem size needed to maintain E >= 0.6
    as p doubles, based on Amdahl + observed serial fractions.

    Uses the average serial fraction f across all (n, p) pairs to estimate
    the speedup achievable at a given p, and from that the required n.
    """
    fracs = []
    for (n, p), T_P in parallel_med.items():
        T_S = serial_med.get(n)
        if T_S and p > 1:
            S = speedup(T_S, T_P)
            f = serial_fraction(S, p)
            if f is not None and 0 < f < 1:
                fracs.append(f)

    if not fracs:
        return

    avg_f = sum(fracs) / len(fracs)
    target_E = 0.6

    print("=" * 50)
    print("BONUS — Iso-Efficiency Analysis")
    print(f"Average serial fraction f ≈ {avg_f:.4f}")
    print(f"Target efficiency E ≥ {target_E}")
    print(f"\n{'p':>6} {'Max S (Amdahl)':>16} {'Achieved E':>12} {'Maintains E≥0.6?':>18}")
    print("-" * 55)

    for p in [1, 2, 4, 8, 16, 32]:
        S_max = 1.0 / (avg_f + (1.0 - avg_f) / p)   # Amdahl's Law
        E_max = S_max / p
        ok    = "YES" if E_max >= target_E else "NO"
        print(f"{p:>6} {S_max:>16.3f} {E_max:>12.4f} {ok:>18}")

    print("=" * 50)
    print("Note: To maintain E≥0.6 as p doubles, increase n proportionally")
    print(f"      so that parallel work ≫ serial overhead (Gustafson's Law).\n")


# ── Run standalone ─────────────────────────────────────────────────────────
if __name__ == "__main__":
    compute_and_save()

"""
Q3 — Parallel Performance Analyzer
src/plot.py  ·  Reads results/metrics.csv and generates all required figures

Plots generated (saved to figures/):
  i.   exec_time.png   — Execution time vs. p (one line per n)
  ii.  speedup.png     — Speedup vs. p + ideal linear dashed line
  iii. efficiency.png  — Efficiency vs. p (one line per n)
  iv.  overhead.png    — Total overhead T_o vs. p
  v.   dashboard.png   — 2×2 subplot dashboard of all 4 plots

Every plot has: title, labelled axes with units, legend.
"""

import csv
import os
import sys
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")           # non-interactive backend (no display needed)
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

# ── Paths ──────────────────────────────────────────────────────────────────
ROOT_DIR    = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
METRICS_CSV = os.path.join(ROOT_DIR, "results", "metrics.csv")
FIG_DIR     = os.path.join(ROOT_DIR, "figures")
os.makedirs(FIG_DIR, exist_ok=True)

# ── Style ──────────────────────────────────────────────────────────────────
COLORS   = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd"]
MARKERS  = ["o", "s", "^", "D", "v"]
FONTSIZE = 11

plt.rcParams.update({
    "font.size":        FONTSIZE,
    "axes.titlesize":   FONTSIZE + 2,
    "axes.labelsize":   FONTSIZE,
    "legend.fontsize":  FONTSIZE - 1,
    "figure.dpi":       130,
})


# ── Load metrics ───────────────────────────────────────────────────────────

def load_metrics(path: str):
    """
    Returns a dict structured as:
        data[n][p] = {metric_name: value, ...}
    """
    data = defaultdict(dict)
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            n = int(row["n"])
            p = int(row["p"])
            data[n][p] = {
                "T_S":          float(row["T_S"]),
                "T_P":          float(row["T_P"]),
                "Speedup_S":    float(row["Speedup_S"]),
                "Efficiency_E": float(row["Efficiency_E"]),
                "Cost_C":       float(row["Cost_C"]),
                "Overhead_T_o": float(row["Overhead_T_o"]),
            }
    return data


def _n_label(n: int) -> str:
    exp = len(str(n)) - 1
    return f"n = 10$^{exp}$"


# ── Individual plots ───────────────────────────────────────────────────────

def plot_exec_time(data, ax=None, save=True):
    standalone = ax is None
    if standalone:
        fig, ax = plt.subplots(figsize=(7, 5))

    for idx, n in enumerate(sorted(data)):
        ps  = sorted(data[n].keys())
        tps = [data[n][p]["T_P"] for p in ps]
        ax.plot(ps, tps, marker=MARKERS[idx % len(MARKERS)],
                color=COLORS[idx % len(COLORS)], label=_n_label(n), linewidth=2)

    ax.set_title("Execution Time vs. Number of Processes")
    ax.set_xlabel("Number of Processes (p)")
    ax.set_ylabel("Execution Time T_P (seconds)")
    ax.set_xticks(sorted({p for n in data for p in data[n]}))
    ax.legend()
    ax.grid(True, linestyle="--", alpha=0.5)

    if standalone and save:
        path = os.path.join(FIG_DIR, "exec_time.png")
        plt.tight_layout()
        plt.savefig(path)
        plt.close()
        print(f"  Saved: {path}")


def plot_speedup(data, ax=None, save=True):
    standalone = ax is None
    if standalone:
        fig, ax = plt.subplots(figsize=(7, 5))

    all_p = sorted({p for n in data for p in data[n]})

    # Ideal linear speedup dashed line
    ax.plot(all_p, all_p, "k--", linewidth=1.5, label="Ideal (S = p)")

    for idx, n in enumerate(sorted(data)):
        ps = sorted(data[n].keys())
        ss = [data[n][p]["Speedup_S"] for p in ps]
        ax.plot(ps, ss, marker=MARKERS[idx % len(MARKERS)],
                color=COLORS[idx % len(COLORS)], label=_n_label(n), linewidth=2)

    ax.set_title("Speedup vs. Number of Processes")
    ax.set_xlabel("Number of Processes (p)")
    ax.set_ylabel("Speedup  S = T_S / T_P")
    ax.set_xticks(all_p)
    ax.legend()
    ax.grid(True, linestyle="--", alpha=0.5)

    if standalone and save:
        path = os.path.join(FIG_DIR, "speedup.png")
        plt.tight_layout()
        plt.savefig(path)
        plt.close()
        print(f"  Saved: {path}")


def plot_efficiency(data, ax=None, save=True):
    standalone = ax is None
    if standalone:
        fig, ax = plt.subplots(figsize=(7, 5))

    # Reference line E = 1.0 (perfect efficiency)
    all_p = sorted({p for n in data for p in data[n]})
    ax.axhline(1.0, color="k", linestyle="--", linewidth=1.2, label="Ideal (E = 1)")
    ax.axhline(0.6, color="gray", linestyle=":", linewidth=1.0, label="E = 0.6 threshold")

    for idx, n in enumerate(sorted(data)):
        ps = sorted(data[n].keys())
        es = [data[n][p]["Efficiency_E"] for p in ps]
        ax.plot(ps, es, marker=MARKERS[idx % len(MARKERS)],
                color=COLORS[idx % len(COLORS)], label=_n_label(n), linewidth=2)

    ax.set_title("Efficiency vs. Number of Processes")
    ax.set_xlabel("Number of Processes (p)")
    ax.set_ylabel("Efficiency  E = S / p")
    ax.set_ylim(0, 1.1)
    ax.set_xticks(all_p)
    ax.legend()
    ax.grid(True, linestyle="--", alpha=0.5)

    if standalone and save:
        path = os.path.join(FIG_DIR, "efficiency.png")
        plt.tight_layout()
        plt.savefig(path)
        plt.close()
        print(f"  Saved: {path}")


def plot_overhead(data, ax=None, save=True):
    standalone = ax is None
    if standalone:
        fig, ax = plt.subplots(figsize=(7, 5))

    for idx, n in enumerate(sorted(data)):
        ps  = sorted(data[n].keys())
        tos = [data[n][p]["Overhead_T_o"] for p in ps]
        ax.plot(ps, tos, marker=MARKERS[idx % len(MARKERS)],
                color=COLORS[idx % len(COLORS)], label=_n_label(n), linewidth=2)

    ax.set_title("Total Overhead vs. Number of Processes")
    ax.set_xlabel("Number of Processes (p)")
    ax.set_ylabel("Total Overhead  T_o = p·T_P − T_S  (seconds)")
    ax.set_xticks(sorted({p for n in data for p in data[n]}))
    ax.legend()
    ax.grid(True, linestyle="--", alpha=0.5)

    if standalone and save:
        path = os.path.join(FIG_DIR, "overhead.png")
        plt.tight_layout()
        plt.savefig(path)
        plt.close()
        print(f"  Saved: {path}")


# ── Dashboard (2×2 grid) ───────────────────────────────────────────────────

def plot_dashboard(data, save=True):
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle("PDC Assignment 4 — Q3: Parallel Performance Dashboard\n"
                 "Workload: Monte Carlo π  |  Roll No: 23F-0567", fontsize=13)

    plot_exec_time(data, ax=axes[0, 0], save=False)
    plot_speedup(data,   ax=axes[0, 1], save=False)
    plot_efficiency(data, ax=axes[1, 0], save=False)
    plot_overhead(data,  ax=axes[1, 1], save=False)

    plt.tight_layout()
    if save:
        path = os.path.join(FIG_DIR, "dashboard.png")
        plt.savefig(path)
        plt.close()
        print(f"  Saved: {path}")


# ── Main entry ─────────────────────────────────────────────────────────────

def generate_all():
    if not os.path.exists(METRICS_CSV):
        print(f"[ERROR] {METRICS_CSV} not found. Run main.py or metrics.py first.")
        sys.exit(1)

    data = load_metrics(METRICS_CSV)
    print("Generating plots ...")
    plot_exec_time(data)
    plot_speedup(data)
    plot_efficiency(data)
    plot_overhead(data)
    plot_dashboard(data)
    print("✅ All figures saved to figures/")


if __name__ == "__main__":
    generate_all()

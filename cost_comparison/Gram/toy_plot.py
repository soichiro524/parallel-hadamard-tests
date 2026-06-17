import csv
import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

plt.rcParams.update({
        "font.size": 14,
    })
plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["ps.fonttype"] = 42


def load_summary_csv(path):
    with open(path, "r", newline="") as f:
        reader = csv.DictReader(f)
        rows = list(reader)

    eps = np.array([float(r["eps"]) for r in rows], dtype=float)
    shots = np.array([float(r["shots"]) for r in rows], dtype=float)
    minv = np.array([float(r["min"]) for r in rows], dtype=float)
    maxv = np.array([float(r["max"]) for r in rows], dtype=float)

    return eps, shots, minv, maxv


def main():
    ht_csv = "cost_comparison/Gram/data/HT_summary.csv"
    pht_csv = "cost_comparison/Gram/data/PHT_summary.csv"

    ht_eps, ht_shots, ht_min, ht_max = load_summary_csv(ht_csv)
    pht_eps, pht_shots, pht_min, pht_max = load_summary_csv(pht_csv)

    if not np.allclose(ht_eps, pht_eps):
        raise ValueError("HT and PHT summaries must use the same eps grid.")

    x = ht_eps

    fig, ax = plt.subplots()

    # Left axis: std (range: min..max with light fill, mean with solid line)
    ht_fill = ax.fill_between(x, ht_min, ht_max, alpha=0.4, label="HT std (12 real/imag min-max)")
    # ht_line, = ax.plot(x, ht_mean, linewidth=2.0, label="HT std (12 real/imag mean)")

    pht_fill = ax.fill_between(x, pht_min, pht_max, alpha=0.4, label="PHT std (12 real/imag min-max)")
    # pht_line, = ax.plot(x, pht_mean, linewidth=2.0, label="PHT std (12 real/imag mean)")

    ax.plot(x, x, linestyle="--", linewidth=1.5, color="black", label=r"Reference: $\varepsilon$")

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"$\varepsilon$")
    ax.set_ylabel("empirical standard deviation")

    # Right axis: total shots
    ax2 = ax.twinx()
    ht_shots_line, = ax2.plot(x, ht_shots, linewidth=2.0, label="HT total shots")
    pht_shots_line, = ax2.plot(x, pht_shots, linewidth=2.0, label="PHT total shots")
    ax2.set_ylabel("total shots", rotation=270, labelpad=15)
    ax2.set_yscale("log")

    # Color tuning: same family but different shade (explicitly set after plotting)
    ht_std_color = "#1f77b4"     # blue
    ht_shots_color = "#0b3d91"   # darker blue
    pht_std_color = "#ff7f0e"    # orange
    pht_shots_color = "#b04a00"  # darker orange

    # ht_line.set_color(ht_std_color)
    ht_fill.set_facecolor(ht_std_color)

    # pht_line.set_color(pht_std_color)
    pht_fill.set_facecolor(pht_std_color)

    ht_shots_line.set_color(ht_shots_color)
    pht_shots_line.set_color(pht_shots_color)
    
    # Legend (collect from both axes)
    handles1, labels1 = ax.get_legend_handles_labels()
    handles2, labels2 = ax2.get_legend_handles_labels()

    # Blank spacer between Reference and total shots
    spacer = Line2D([], [], linestyle="none", marker=None)

    handles = handles1 + [spacer] + handles2
    labels = labels1 + [""] + labels2

    ax.legend(
        handles, labels,
        loc="upper left",
        bbox_to_anchor=(1.3, 1.0),
        borderaxespad=0.0
    )

    # ax.set_title("HT vs PHT: empirical std range/mean and total shots")

    fig.tight_layout()
    w, h = fig.get_size_inches()
    print("current figsize =", (w, h))

    outpath = "cost_comparison/Gram/plots/HT_PHT_std_totalshots.pdf"
    os.makedirs(os.path.dirname(outpath), exist_ok=True)
    fig.savefig(outpath, bbox_inches="tight")


if __name__ == "__main__":
    main()

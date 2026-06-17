import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.patches import Patch
import compare
import os

method_list = compare.method_list
method_colors_list = compare.method_colors_list

# fixed values
cost_per_task = 0.3  # [USD] 
true_value = 1e-2 # true value to be estimated
M = 5

n_points = int(1e3)  # Number of points in each dimension
epsilon_values = np.logspace(-5, -2, n_points)
cost_per_shot_values = np.logspace(-4, -1, n_points)

epsilon_mesh, cost_per_shot_mesh = np.meshgrid(epsilon_values, cost_per_shot_values)

# Evaluate all cost functions
costs = np.array([
    compare.calculate_cost_general(cost_per_task, cost_per_shot_mesh, epsilon_mesh, method, true_value, M)
    for method in method_list
])  # shape: (3, n_points, n_points)

# Determine winning method at each grid point
winners = np.argmin(costs, axis=0)  # shape: (n_points, n_points)

# Plot the decision map with custom colormap
cmap = ListedColormap(method_colors_list)
norm = BoundaryNorm(boundaries=np.arange(len(method_colors_list)+1)-0.5, ncolors=len(method_colors_list))

fig, ax = plt.subplots(figsize=(841.89 / 72, 595.276 / 72))
pcm = ax.pcolormesh(epsilon_mesh, cost_per_shot_mesh, winners, cmap=cmap, norm=norm, shading='auto')

fixed_points = [
    ("IBEX-Q1 (AQT)"    , 0.0235),
    ("Forte (IonQ)"     , 0.08),
    ("Emerald (IQM)"    , 0.0016),
    ("Garnet (IQM)"     , 0.0145),
    ("Aquila (QuEra)"   , 0.01),
    ("Ankaa (Rigetti)"  , 0.0009),
    ("Cepheus (Rigetti)", 0.000425)
]
for label, cost_per_shot in fixed_points:
    ax.axhline(y=cost_per_shot, color='black', linestyle='--', linewidth=2, label=label)
    # Add label text below the horizontal line
    if label == "Aria (IonQ)":
        ax.text(
            epsilon_values[5],    # slightly right of leftmost x (log scale)
            cost_per_shot * 1.05, # slightly above the line
            label,
            color='black',
            fontsize=20,
            verticalalignment='bottom',
            horizontalalignment='left',
        )
    else:
        ax.text(
            epsilon_values[5],    # slightly right of leftmost x (log scale)
            cost_per_shot * 0.95, # slightly below the line
            label,
            color='black',
            fontsize=20,
            verticalalignment='top',
            horizontalalignment='left',
    )

ax.tick_params(axis='both', labelsize=20)
ax.set_xscale('log')
ax.set_yscale('log')
ax.set_xlabel(r"$\epsilon$", fontsize=20)
ax.set_ylabel("financial cost per shot [USD]", fontsize=20)

# Add method labels to the plot
ax.text(
    epsilon_values[int(n_points * 0.3)],  # left side (HT)
    cost_per_shot_values[int(n_points * 0.5)],
    "HT",
    fontsize=30,
    color='black',
    fontweight='bold',
    ha='center',
    va='center',
)
ax.text(
    epsilon_values[int(n_points * 0.85)],  # right side (PHT)
    cost_per_shot_values[int(n_points * 0.5)],
    "PHT",
    fontsize=30,
    color='black',
    fontweight='bold',
    ha='center',
    va='center',
)

# Build legend: method patches + fixed-point labels
method_patches = [
    Patch(
        facecolor=method_colors_list[i],
        label=f"{'PHT (our work)' if method_list[i] == 'PHT' else method_list[i]}"
    )
    for i in range(len(method_list))
]

fixed_handles, fixed_labels = ax.get_legend_handles_labels()

all_handles = method_patches + fixed_handles
all_labels  = [p.get_label() for p in method_patches] + fixed_labels
# remove duplicates
unique = dict(zip(all_labels, all_handles))

# plt.show()
outpath = "cost_comparison/arbitrary_prefix/plots/financial_cost.png"
os.makedirs(os.path.dirname(outpath), exist_ok=True)
plt.savefig(outpath, format="png", dpi=300)

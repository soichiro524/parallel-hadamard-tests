import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.patches import Patch
import compare
import os

method_list = compare.method_list
method_colors_list = compare.method_colors_list

# fixed values
cost_per_shot = 100 * 1e-6  #[s] (100us)
true_value = 1e-2 # true value to be estimated
M = 5

n_points = int(1e3)  # Number of points in each dimension
epsilon_values = np.logspace(-5, -2, n_points) # must be smaller than true_value
cost_per_task_values = np.logspace(1, 5, n_points)

epsilon_mesh, cost_per_task_mesh = np.meshgrid(epsilon_values, cost_per_task_values)

# Evaluate all cost functions
costs = np.array([
    compare.calculate_cost_general(cost_per_task_mesh, cost_per_shot, epsilon_mesh, method, true_value, M)
    for method in method_list
])  # shape: (3, n_points, n_points)

# Determine winning method at each grid point
winners = np.argmin(costs, axis=0)  # shape: (n_points, n_points)

# Plot the decision map with custom colormap
cmap = ListedColormap(method_colors_list)
norm = BoundaryNorm(boundaries=np.arange(len(method_colors_list)+1)-0.5, ncolors=len(method_colors_list))

# A4 landscape size: 841.89 x 595.276 pt = 11.6929 x 8.2677 inch
fig, ax = plt.subplots(
    figsize=(841.89 / 72, 595.276 / 72),
    constrained_layout=True,
    )
pcm = ax.pcolormesh(epsilon_mesh, cost_per_task_mesh, winners, cmap=cmap, norm=norm, shading='auto')

# Add a horizontal line
fixed_points = [
    (60,       "minute", "#34314c"),
    (60*60,    "hour",   "#34314c"),
    (60*60*24, "day" ,   "#34314c"),
]
for cost_per_shot_temp, label, color in fixed_points:
    ax.axhline(y=cost_per_shot_temp, color=color, linestyle='--', linewidth=2, label=label)
    # Add label text below the horizontal line
    ax.text(
        epsilon_values[5],    # slightly right of leftmost x (log scale)
        cost_per_shot_temp * 0.9, # slightly below the line
        label,
        color='black',
        fontsize=30,
        verticalalignment='top',
        horizontalalignment='left',
    )

ax.tick_params(axis='both', labelsize=30, length=8)
ax.set_xscale('log')
ax.set_yscale('log')
ax.set_xlabel(r"$\epsilon$", fontsize=30)
ax.set_ylabel("time cost per task [s]", fontsize=30)

# Add method labels to the plot
ax.text(
    epsilon_values[int(n_points * 0.05)],  # left side (HT)
    cost_per_task_values[int(n_points * 0.05)],
    "HT",
    fontsize=30,
    color='black',
    fontweight='bold',
    ha='center',
    va='center',
)
ax.text(
    epsilon_values[int(n_points * 0.5)],  # right side (PHT)
    cost_per_task_values[int(n_points * 0.5)],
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
outpath = "cost_comparison/arbitrary_prefix/plots/time_cost.png"
os.makedirs(os.path.dirname(outpath), exist_ok=True)

fig.savefig(
    outpath,
    format="png",
    dpi=300,
    bbox_inches="tight",
    pad_inches=0.1,
)

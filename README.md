# Parallel Hadamard Tests

This repository contains Python scripts for reproducing the Gram-matrix comparison in the paper ([arXiv:2607.12344](https://arxiv.org/abs/2607.12344)). The scripts compare the empirical standard deviations and total shot counts of the Hadamard test (HT) and the parallel Hadamard test (PHT).

## Setup

Run the following commands from the repository root.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip3 install -r requirements.txt
```

The dependency versions in `requirements.txt` were chosen to match the
environment used to generate the figures.

## Run the Gram-Matrix Simulations

Run the simulation scripts to generate the CSV summaries and circuit diagrams. The repeated Qiskit Aer simulations can take a while.

```bash
python3 cost_comparison/Gram/toy_simulation_HT.py
python3 cost_comparison/Gram/toy_simulation_PHT.py
```

The scripts use Qiskit to draw one logical circuit per method before transpilation.

- `cost_comparison/Gram/plots/HT_circuit.pdf` shows the HT circuit for the real part of the first off-diagonal pair, `U_00` and `U_01`.
- `cost_comparison/Gram/plots/PHT_circuit.pdf` shows the single PHT circuit that estimates the real and imaginary parts of all six off-diagonal pairs. Barriers mark the `U_00`, `U_01`, `U_10`, and `U_11` blocks in order. The `U_00` block is empty because it represents the identity. The measurement-basis rotations follow the `U_11` block. The wires are labeled `r_1`–`r_3`, `q_1`–`q_4`, and `q_{sys,1}`–`q_{sys,2}`.

The simulations write their summaries to `cost_comparison/Gram/data/HT_summary.csv` and `cost_comparison/Gram/data/PHT_summary.csv`.

## Plot the Gram-Matrix Comparison

Use the supplied CSV summaries or the summaries from a new simulation run.

```bash
python3 cost_comparison/Gram/toy_plot.py
```

The comparison figure is saved to `cost_comparison/Gram/plots/HT_PHT_std_totalshots.pdf`.

# Parallel Hadamard Tests

This repository contains Python scripts for reproducing the cost-comparison figures used in the paper ([arXiv:2607.12344](https://arxiv.org/abs/2607.12344)). The scripts compare standard Hadamard Test (HT) workflows with Parallel Hadamard Test (PHT) workflows.

## Setup

Run the following commands from the repository root.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip3 install -r requirements.txt
```

The dependency versions in `requirements.txt` were chosen to match the
environment used to generate the figures.

## Reproduce the Figures

Generate the arbitrary-prefix cost figures.

```bash
python3 cost_comparison/arbitrary_prefix/compare_time_cost.py
python3 cost_comparison/arbitrary_prefix/compare_financial_cost.py
```

These commands create:

- `cost_comparison/arbitrary_prefix/plots/time_cost.png`
- `cost_comparison/arbitrary_prefix/plots/financial_cost.png`

Generate the Gram-matrix HT/PHT simulation summaries.
The HT/PHT simulation scripts can take a while because they run repeated
Qiskit Aer simulations.
By using the csv data we provided, you can skip this step.

```bash
python3 cost_comparison/Gram/toy_simulation_HT.py
python3 cost_comparison/Gram/toy_simulation_PHT.py
```

These commands only create CSV summary files:

- `cost_comparison/Gram/data/HT_summary.csv`
- `cost_comparison/Gram/data/PHT_summary.csv`

Generate the Gram-matrix comparison figure from the CSV summaries.

```bash
python3 cost_comparison/Gram/toy_plot.py
```

This command creates:

- `cost_comparison/Gram/plots/HT_PHT_std_totalshots.pdf`

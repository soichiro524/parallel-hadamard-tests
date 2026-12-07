# Qiskit versions assumed:
# qiskit 1.1.1, qiskit-aer 0.14.2

from itertools import product, combinations
import csv
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from qiskit import QuantumCircuit, transpile
from qiskit_aer import AerSimulator


def build_hadamard_test_circuit_for_x_string(binary_bits, part="real"):
    """
    Hadamard test circuit to estimate Re/Im(<psi|V|psi>) where:
      - |psi> = |0...0> on n system qubits
      - V is an X-string specified by binary_bits (length n)
    Ancilla is qubit 0, system are qubits 1..n, measure ancilla in Z.
    """
    if part not in {"real", "imag"}:
        raise ValueError("part must be 'real' or 'imag'.")

    n = len(binary_bits)
    qc = QuantumCircuit(1 + n, 1)

    qc.h(0)
    for k, b in enumerate(binary_bits):
        if b == 1:
            qc.cx(0, 1 + k)
    if part == "imag":
        qc.sdg(0)
    qc.h(0)

    qc.measure(0, 0)
    return qc


def expz_from_counts(counts, shots):
    """<Z> on ancilla from counts."""
    return (counts.get("0", 0) - counts.get("1", 0)) / shots


def prepare_problem(n=2, seed_transpiler=1234, optimization_level=3, *, circuit_plot_path=None):
    """
    Pre-build and transpile the Hadamard-test circuits for all off-diagonal pairs (i<j) for M=2^n.
    Both real and imaginary parts are estimated with separate HT circuits.
    If circuit_plot_path is given, save the first logical circuit as a diagram.
    Returns:
      backend, tqcs, pair_meta, bitstrings
    """
    bitstrings = list(product([0, 1], repeat=n))
    M = len(bitstrings)

    pairs = list(combinations(range(M), 2))  # all (i,j), i<j
    circuits = []
    pair_meta = []

    for (i, j) in pairs:
        si = bitstrings[i]
        sj = bitstrings[j]
        xor_bits = tuple((a ^ b) for a, b in zip(si, sj))  # U_i^† U_j = X^{si xor sj}
        for part in ("real", "imag"):
            qc = build_hadamard_test_circuit_for_x_string(xor_bits, part=part)
            qc.name = f"HT_{part}_i{i}_j{j}_xor{''.join(map(str, xor_bits))}"
            circuits.append(qc)
            pair_meta.append(
                {
                    "i": i,
                    "j": j,
                    "si": si,
                    "sj": sj,
                    "xor_bits": xor_bits,
                    "part": part,
                }
            )

    if circuit_plot_path is not None and circuits:
        plot_path = Path(circuit_plot_path)
        plot_path.parent.mkdir(parents=True, exist_ok=True)
        plt.close(circuits[0].draw(output="mpl", filename=plot_path, fold=-1))

    backend = AerSimulator()
    tqcs = transpile(
        circuits,
        backend,
        optimization_level=optimization_level,
        seed_transpiler=seed_transpiler,
    )
    return backend, tqcs, pair_meta, bitstrings


def experimental_std_list(
    eps,
    backend,
    tqcs,
    trials=300,
    seed_base=1234,
    max_aer_shots=2_000_000,
):
    """
    Returns a list of standard deviations for all real/imag off-diagonal quantities.
    Shots are set to N = ceil(1/eps^2).

    If shots exceed max_aer_shots, raise an error.
    """
    shots = int(np.ceil(1.0 / (eps ** 2)))
    if shots > max_aer_shots:
        raise ValueError(
            f"shots (=ceil(1/eps^2)={shots}) exceeds max_aer_shots ({max_aer_shots})."
        )

    num_estimators = len(tqcs)

    # Aer-based workflow (closest to the Hadamard-test simulation)
    estimates = np.zeros((trials, num_estimators), dtype=float)
    for r in range(trials):
        seed_r = seed_base + r
        job = backend.run(tqcs, shots=shots, seed_simulator=seed_r)
        result = job.result()

        for k in range(num_estimators):
            try:
                counts = result.get_counts(tqcs[k])
            except Exception:
                counts = result.get_counts(k)
            estimates[r, k] = expz_from_counts(counts, shots)

    stds = estimates.std(axis=0, ddof=1)
    return stds.tolist()


def main():
    # ----- knobs -----
    n = 2
    trials = 300
    seed_base = 1234
    max_aer_shots = 2_000_000

    # eps grid: choose 1/eps^2 from 1e2 to 1e6, log-spaced, 100 points
    inv_eps2_list = np.logspace(2, 6, 100)
    eps_list = 1.0 / np.sqrt(inv_eps2_list)

    # Check the smallest eps (largest shots) first; if too large, exit with error.
    eps_min = float(np.min(eps_list))
    shots_min = int(np.ceil(1.0 / (eps_min ** 2)))
    if shots_min > max_aer_shots:
        raise RuntimeError(
            f"Smallest eps={eps_min:.3e} gives shots=ceil(1/eps^2)={shots_min}, "
            f"which exceeds max_aer_shots={max_aer_shots}."
        )

    # Prepare once
    backend, tqcs, pair_meta, bitstrings = prepare_problem(
        n=n,
        seed_transpiler=seed_base,
        optimization_level=3,
        circuit_plot_path="cost_comparison/Gram/plots/HT_circuit.pdf",
    )

    # Collect experimental stds: shape (len(eps_list), 12)
    experimental_stds = np.zeros((len(eps_list), len(tqcs)), dtype=float)

    for idx, eps in enumerate(eps_list):
        print(f"Running for eps={eps:.1e} ({idx+1}/{len(eps_list)})...")
        experimental_stds[idx, :] = experimental_std_list(
            eps=eps,
            backend=backend,
            tqcs=tqcs,
            trials=trials,
            seed_base=seed_base + 10_000 * idx,  # separate seeds per eps
            max_aer_shots=max_aer_shots,
        )

    # ----- optional: print a compact table -----
    print("bitstrings (index -> s):")
    for idx, s in enumerate(bitstrings):
        print(f"  {idx}: {s}")

    print("\nOff-diagonal estimators (12 quantities):")
    for k, meta in enumerate(pair_meta):
        print(
            f"  k={k}: part={meta['part']:>4}, (i,j)=({meta['i']},{meta['j']}), "
            f"si={meta['si']}, sj={meta['sj']}, xor={meta['xor_bits']}"
        )

    print("\nSummary (1/eps^2, mean std, min std, max std):")
    for idx, inv_eps2 in enumerate(inv_eps2_list):
        r = experimental_stds[idx, :]
        print(
            f"  1/eps^2={inv_eps2:.1f}  mean={r.mean():.4f}  min={r.min():.4f}  max={r.max():.4f}"
        )

    # Save summary to CSV
    csv_path = "cost_comparison/Gram/data/HT_summary.csv"
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["inv_eps2", "eps", "shots", "mean", "min", "max"])
        for idx, inv_eps2 in enumerate(inv_eps2_list):
            eps = float(eps_list[idx])
            shots = len(tqcs) * int(np.ceil(1.0 / (eps ** 2)))
            r = experimental_stds[idx, :]
            writer.writerow(
                [float(inv_eps2), eps, shots, float(r.mean()), float(r.min()), float(r.max())]
            )


if __name__ == "__main__":
    main()

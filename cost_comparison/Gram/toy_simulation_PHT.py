# Run from the repository root: python3 cost_comparison/Gram/toy_simulation_PHT.py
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


# -----------------------------
# PHT (Gram matrix) circuit parts
# -----------------------------
def build_pht_gram_circuit(bitstrings, n_sys: int, *, with_barriers: bool = False) -> QuantumCircuit:
    """
    Build the simultaneous Gram PHT circuit of Fig. 7.

    The M-1 additional ancillas r are measured in Y. The M branch ancillas q
    control the U_m blocks and are measured in X. All measurements are terminal.
    Set with_barriers to separate the controlled unitaries and readout in the diagram.
    """
    M = len(bitstrings)
    num_r = M - 1
    num_ancillas = num_r + M
    anc_r = list(range(num_r))
    anc_q = list(range(num_r, num_ancillas))
    sys = list(range(num_ancillas, num_ancillas + n_sys))

    qc = QuantumCircuit(num_ancillas + n_sys, num_ancillas)

    # After each W-state ladder step, mark the branches that advanced by
    # preparing |+> on r[m] if the excitation reached q[m+1].
    qc.x(anc_q[0])
    for m in range(num_r):
        phi = 2.0 * np.arccos(np.sqrt(1.0 / (M - m)))
        qc.cry(phi, anc_q[m], anc_q[m + 1])
        qc.cx(anc_q[m + 1], anc_q[m])
        qc.ch(anc_q[m + 1], anc_r[m])

    # Apply each controlled X-string to the system.
    for m, s in enumerate(bitstrings):
        if with_barriers:
            bitstring = "".join(map(str, s))
            qc.barrier(label=f"$U_{{{bitstring}}}$")
        for k, b in enumerate(s):
            if b == 1:
                qc.cx(anc_q[m], sys[k])

    if with_barriers:
        qc.barrier()

    for r in anc_r:
        qc.sdg(r)
        qc.h(r)
    qc.h(anc_q)

    if with_barriers:
        qc.barrier()

    # Classical bits store the r outcomes first, then the q outcomes.
    qc.measure(range(num_ancillas), range(num_ancillas))
    return qc


def save_pht_circuit_diagram(bitstrings, n_sys: int, path: Path) -> None:
    diagram = build_pht_gram_circuit(bitstrings, n_sys, with_barriers=True)
    figure = diagram.draw(output="mpl", fold=-1, plot_barriers=True)

    M = len(bitstrings)
    wire_labels = [f"$r_{{{i}}}$" for i in range(1, M)]
    wire_labels += [f"$q_{{{i}}}$" for i in range(1, M + 1)]
    wire_labels += [rf"$q_{{\mathrm{{sys}},{i}}}$" for i in range(1, n_sys + 1)]

    # Qiskit names the wires of the default quantum register q starting at zero.
    wire_artists = (
        text for text in figure.axes[0].texts if text.get_text().startswith("${q}")
    )
    for artist, label in zip(wire_artists, wire_labels, strict=True):
        artist.set_text(label)

    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, bbox_inches="tight")
    plt.close(figure)


# -----------------------------
# Post-processing: simultaneous Re/Im Gram estimates
# -----------------------------
def _z_values_from_count_key(key: str, num_bits: int) -> np.ndarray:
    """
    Convert a classical bitstring key into z_m in {+1,-1} for m=0..num_bits-1.
    Qiskit count keys are typically MSB...LSB for classical bits, so c0 is rightmost.
    Bit m corresponds to key[-1-m].
    """
    key = key.replace(" ", "")
    if len(key) < num_bits:
        key = key.zfill(num_bits)
    # z_m = +1 if bit is 0 else -1
    return np.array([+1 if key[-1 - m] == "0" else -1 for m in range(num_bits)], dtype=int)


def estimates_from_counts_pht(counts: dict, shots: int, M: int, pairs) -> np.ndarray:
    """
    From r/q ancilla measurement counts, compute Re and Im estimates for all
    <psi|U_i^† U_j|psi> with (i,j) in pairs.

    The returned order is interleaved:
      [Re(i0,j0), Im(i0,j0), Re(i1,j1), Im(i1,j1), ...].

    For each shot, Eq. (28) gives M * x_i * x_j times the product of
    (1 + 1j * y_k) / sqrt(2) for k = i, ..., j-1, where x and y denote
    the measured Pauli eigenvalues.
    """
    num_r = M - 1
    estimate_sum = np.zeros(2 * len(pairs), dtype=float)

    for key, count in counts.items():
        outcomes = _z_values_from_count_key(key, num_r + M)
        phase_factors = (1.0 + 1j * outcomes[:num_r]) / np.sqrt(2.0)
        x = outcomes[num_r:]
        for idx, (i, j) in enumerate(pairs):
            sample = M * x[i] * x[j] * np.prod(phase_factors[i:j])
            estimate_sum[2 * idx] += count * sample.real
            estimate_sum[2 * idx + 1] += count * sample.imag

    return estimate_sum / shots


# -----------------------------
# Experiment wrapper: return 12 empirical standard deviations
# -----------------------------
def experimental_std_list_pht(
    eps: float,
    backend,
    tqc,
    M: int,
    pairs,
    trials: int = 300,
    seed_base: int = 1234,
    max_aer_shots: int = 20_000_000,
):
    """
    For a given eps, set shots as Nshot = ceil(M^2/(2 eps^2)) for the
    Gram PHT estimator at zero overlap, then run 'trials' independent
    experiments and compute the sample std of each real/imag estimator.

    Returns: list of length 12 containing sample_std values for each pair/part.

    Note: For very small eps, shots become huge. When shots > max_aer_shots, we switch to a
    fast normal sampling model for this benchmark where all true values are x=0 and the
    component estimators have variance M^2/(2 shots).
    """
    shots = int(np.ceil((M * M) / (2.0 * eps * eps)))
    num_estimators = 2 * len(pairs)

    if shots <= max_aer_shots:
        # Aer simulation of the actual PHT circuit
        estimates = np.zeros((trials, num_estimators), dtype=float)

        for r in range(trials):
            seed_r = seed_base + r
            job = backend.run(tqc, shots=shots, seed_simulator=seed_r)
            result = job.result()
            counts = result.get_counts()

            estimates[r, :] = estimates_from_counts_pht(counts, shots, M, pairs)

        stds = estimates.std(axis=0, ddof=1)
        return stds.tolist(), shots, "aer"

    else:
        # Fast model for this x=0 benchmark: Var(estimator) = M^2/(2 shots).
        rng = np.random.default_rng(seed_base)
        sigma = M / np.sqrt(2.0 * shots)
        estimates = rng.normal(loc=0.0, scale=sigma, size=(trials, num_estimators))

        stds = estimates.std(axis=0, ddof=1)
        return stds.tolist(), shots, "normal"


# -----------------------------
# Main: eps sweep + CSV summary
# -----------------------------
def main():
    # Setup: n_sys=2, M=4, U_s are X-strings labeled by s in {00,01,10,11}, psi=|00>
    n_sys = 2
    bitstrings = list(product([0, 1], repeat=n_sys))  # M=4
    M = len(bitstrings)

    # Off-diagonal pairs; each pair contributes Re and Im estimators.
    pairs = list(combinations(range(M), 2))

    # eps grid: choose 1/eps^2 from 1e2 to 1e6, log-spaced, 100 points
    inv_eps2_list = np.logspace(2, 6, 100)
    eps_list = 1.0 / np.sqrt(inv_eps2_list)

    # Trials per eps (independent repeats to estimate std)
    trials = 300
    seed_base = 1234
    max_aer_shots = 20_000_000

    # Compute shots for the smallest eps first; this controls whether Aer or the fast model is used.
    eps_min = float(np.min(eps_list))
    shots_min = int(np.ceil((M * M) / (2.0 * eps_min * eps_min)))
    if shots_min > max_aer_shots:
        print(
            f"shots for smallest eps (eps={eps_min:.3e}) is {shots_min}, which exceeds "
            f"max_aer_shots={max_aer_shots}; using the fast x=0 normal model for those points."
        )

    # Draw the logical circuit used to estimate all 12 quantities.
    qc = build_pht_gram_circuit(bitstrings=bitstrings, n_sys=n_sys)
    plot_path = Path("cost_comparison/Gram/plots/PHT_circuit.pdf")
    save_pht_circuit_diagram(bitstrings, n_sys, plot_path)

    backend = AerSimulator()
    tqc = transpile(qc, backend, optimization_level=3, seed_transpiler=seed_base)

    # Collect experimental stds: shape (len(eps_list), 12)
    experimental_stds = np.zeros((len(eps_list), 2 * len(pairs)), dtype=float)
    shot_list = []
    mode_list = []

    for idx, eps in enumerate(eps_list):
        print(f"Running for eps={eps:.1e} ({idx+1}/{len(eps_list)})...")
        r, shots, mode = experimental_std_list_pht(
            eps=eps,
            backend=backend,
            tqc=tqc,
            M=M,
            pairs=pairs,
            trials=trials,
            seed_base=seed_base + 10_000 * idx,  # separate seeds per eps
            max_aer_shots=max_aer_shots,
        )
        experimental_stds[idx, :] = np.array(r, dtype=float)
        shot_list.append(shots)
        mode_list.append(mode)

    # Optional: print summary
    print("==== Setup ====")
    print(f"n_sys={n_sys}, M={M}, ancillas={qc.num_clbits}, estimators={2 * len(pairs)}")
    print("bitstrings (index -> s):")
    for idx, s in enumerate(bitstrings):
        print(f"  {idx}: {s}")

    print("\nEstimators (i<j):")
    for k, (i, j) in enumerate(pairs):
        print(f"  k={2 * k}: Re(i,j)=({i},{j})")
        print(f"  k={2 * k + 1}: Im(i,j)=({i},{j})")

    print("\n==== Summary per eps ====")
    for idx, eps in enumerate(eps_list):
        r = experimental_stds[idx, :]
        print(
            f"inv_eps2={inv_eps2_list[idx]:.3e}  eps={eps:.3e}  shots={shot_list[idx]}  mode={mode_list[idx]:>8} | "
            f"mean={r.mean():.4f}  min={r.min():.4f}  max={r.max():.4f}"
        )

    # Save summary to CSV
    csv_path = "cost_comparison/Gram/data/PHT_summary.csv"
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["inv_eps2", "eps", "shots", "mode", "mean", "min", "max"])
        for idx, eps in enumerate(eps_list):
            r = experimental_stds[idx, :]
            writer.writerow(
                [
                    float(inv_eps2_list[idx]),
                    float(eps),
                    int(shot_list[idx]),
                    str(mode_list[idx]),
                    float(r.mean()),
                    float(r.min()),
                    float(r.max()),
                ]
            )


if __name__ == "__main__":
    main()

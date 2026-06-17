# Qiskit versions assumed:
# qiskit 1.1.1, qiskit-aer 0.14.2

from itertools import product, combinations
import csv
import numpy as np
import os

from qiskit import QuantumCircuit, transpile
from qiskit_aer import AerSimulator


# -----------------------------
# PHT (Gram matrix) circuit parts
# -----------------------------
def vw_w_state_prep_circuit(M: int) -> QuantumCircuit:
    """
    Construct VW(M) that prepares |W> from |0>^M using the adjacent ladder
    used for the Gram PHT checks and Fig. 17-style circuit:
      start |100..0>, then distribute the amplitude along adjacent qubits.
    """
    qc = QuantumCircuit(M, name=f"VW({M})")
    if M == 1:
        qc.x(0)
        return qc

    qc.x(0)  # |100...0>

    for step in range(1, M):
        denominator = M - step + 1
        phi = 2.0 * np.arccos(np.sqrt(1.0 / denominator))
        control = step - 1
        target = step
        qc.cry(phi, control, target)
        qc.cx(target, control)

    return qc


def build_pht_gram_circuit(bitstrings, n_sys: int) -> QuantumCircuit:
    """
    Build the Fig. 17-style simultaneous Gram PHT circuit.

    The circuit uses two M-qubit ancilla registers:
      - A register: carries the extra phase information for simultaneous real/imag estimates.
      - B register: holds the W-state index and controls each U_m.

    It estimates both Re and Im parts from one circuit type. No mid-circuit
    measurement or reset is used; all A/B ancillas are measured at the end.
    """
    M = len(bitstrings)
    anc_a = list(range(M))
    anc_b = list(range(M, 2 * M))
    sys = list(range(2 * M, 2 * M + n_sys))

    qc = QuantumCircuit(2 * M + n_sys, 2 * M)

    # (1) Prepare |W> on B.
    vw = vw_w_state_prep_circuit(M)
    qc.append(vw.to_gate(), anc_b)

    # (2) Prepare (|0> + |e_m>)/sqrt(2) on the matching A qubit when B_m is active.
    for m in range(M):
        qc.ch(anc_b[m], anc_a[m])

    # (3) Controlled-U_m (each is an X-string): apply CX from B_m to each active system qubit.
    for m, s in enumerate(bitstrings):
        for k, b in enumerate(s):
            if b == 1:
                qc.cx(anc_b[m], sys[k])

    # (4) Measure real and imaginary components in one circuit type.
    # Sdg on A matches the sign convention used in check/check_Gram.py.
    for q in anc_a:
        qc.sdg(q)
        qc.h(q)
    for q in anc_b:
        qc.h(q)

    # (5) Measure ancillas only: classical bits [0:M) are A, [M:2M) are B.
    for m in range(M):
        qc.measure(anc_a[m], m)
        qc.measure(anc_b[m], M + m)

    return qc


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
    From A/B ancilla measurement counts, compute Re and Im estimates for all
    <psi|U_i^† U_j|psi> with (i,j) in pairs.

    The returned order is interleaved:
      [Re(i0,j0), Im(i0,j0), Re(i1,j1), Im(i1,j1), ...].

    Same-shot averages of the two Fig. 17 expressions are used:
      Re = M/2 * (<Z_Bi Z_Bj> + <Z_Ai Z_Aj Z_Bi Z_Bj>)
      Im = M/2 * (-<Z_Ai Z_Bi Z_Bj> + <Z_Aj Z_Bi Z_Bj>)
    """
    estimate_sum = np.zeros(2 * len(pairs), dtype=float)

    for key, c in counts.items():
        z = _z_values_from_count_key(key, 2 * M)
        z_a = z[:M]
        z_b = z[M:]
        for idx, (i, j) in enumerate(pairs):
            bb = z_b[i] * z_b[j]
            real_sample = 0.5 * M * (bb + z_a[i] * z_a[j] * bb)
            imag_sample = 0.5 * M * (-z_a[i] * bb + z_a[j] * bb)
            estimate_sum[2 * idx] += real_sample * c
            estimate_sum[2 * idx + 1] += imag_sample * c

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
    For a given eps, set shots as Nshot = ceil(M^2/(2 eps^2)) for the Fig. 17
    same-shot average estimator at x=0, then run 'trials' independent
    experiments and compute the sample std of each real/imag estimator.

    Returns: list of length 12 containing sample_std values for each pair/part.

    Note: For very small eps, shots become huge. When shots > max_aer_shots, we switch to a
    fast normal sampling model for this benchmark where all true values are x=0 and the
    Fig. 17 same-shot averaged estimators have variance M^2/(2 shots).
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

    # Build + transpile ONE PHT circuit (single circuit gives all 12 quantities)
    qc = build_pht_gram_circuit(bitstrings=bitstrings, n_sys=n_sys)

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
    print(f"n_sys={n_sys}, M={M}, ancillas={2 * M}, estimators={2 * len(pairs)}")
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

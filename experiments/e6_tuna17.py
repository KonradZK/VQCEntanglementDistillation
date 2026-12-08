"""E6 / RQ5: obwody destylacji dla prawdziwego sprzętu (Tuna-17 przez Quantum Inspire).

Jak to działa:
1. Wybieramy jeden punkt pracy (F0, wiek) i bierzemy kąty z modelu (DEJMPS albo wyuczony M4).
2. Stany wejściowe przybliżamy stanami diagonalnymi w bazie Bella (twirling Pauliego):
   każdą z 4 x 4 kombinacji błędów obu par przygotowujemy osobnym obwodem i ważymy wynik.
3. Para zachowana jest mierzona w bazie ZZ albo XX; z wyników liczymy p_succ, Q_Z, Q_X, r i K.
4. Domyślnie obwody idą na lokalny symulator Aer i wynik jest porównany z dokładną symulacją.

Uruchomienie na sprzęcie: podmień `get_backend()` na backend Quantum Inspire
(pakiet `quantuminspire`, wymaga konta i tokenu). Ta część NIE była testowana na sprzęcie.
"""

from common import Timer, parser, save

import itertools
import math

import numpy as np
import torch

from distill import Scenario
from distill.metrics import bell_weights, h2, summarize
from distill.noise import BELL_ORDER, bell_diagonal
from distill.protocols import DEJMPS, StaticVQC, dejmps_angles
from distill.simulate import run_two_to_one
from distill.train import fixed_ages, train_multistart
from distill.linalg import rot

# Błąd Pauliego na kubicie Alicji, który zamienia Phi+ w dany stan Bella.
PAULI_FOR_BELL = {"phi_p": "", "psi_p": "x", "psi_m": "xz", "phi_m": "z"}


def get_backend():
    from qiskit_aer import AerSimulator

    return AerSimulator()


def build_circuit(angles: np.ndarray, err_old: str, err_new: str, basis: str):
    """Obwód na 4 kubitach: 0=A1, 1=B1 (para starsza), 2=A2, 3=B2 (para świeża)."""
    from qiskit import QuantumCircuit

    qc = QuantumCircuit(4, 4)
    for a, b, err in ((0, 1, err_old), (2, 3, err_new)):
        qc.h(a)
        qc.cx(a, b)
        if "z" in err:
            qc.z(a)
        if "x" in err:
            qc.x(a)
    qc.barrier()
    for layer, cnots in ((0, True), (1, False)):
        for q in range(4):
            phi, theta, omega = angles[layer, q]
            qc.rz(phi, q)
            qc.ry(theta, q)
            qc.rz(omega, q)
        if cnots:  # świeża para zachowana: CNOT z kubitów pary 2 na kubity pary 1 (lokalnie)
            qc.cx(2, 0)
            qc.cx(3, 1)
    if basis == "XX":
        qc.h(2)
        qc.h(3)
    qc.measure(range(4), range(4))
    return qc


def stats_from_counts(counts: dict) -> tuple[float, float]:
    """(P(akceptacja), P(akceptacja i niezgodność na zachowanej parze))."""
    shots = sum(counts.values())
    acc = mis = 0
    for bitstr, c in counts.items():
        b = bitstr.replace(" ", "")[::-1]  # Qiskit: klasyczny bit 0 jest na końcu napisu
        if b[0] == b[1]:
            acc += c
            if b[2] != b[3]:
                mis += c
    return acc / shots, mis / shots


def main():
    p = parser(__doc__)
    p.add_argument("--F0", type=float, default=0.85)
    p.add_argument("--age", type=float, default=0.2)
    p.add_argument("--shots", type=int, default=4000)
    p.add_argument("--model", choices=["dejmps", "vqc"], default="vqc")
    args = p.parse_args()

    sc = Scenario(F0=args.F0, T1_over_T2=10)
    ages = torch.tensor([args.age])
    rho_old, rho_new = sc.pair_states(ages)
    # twirling Pauliego: zostawiamy tylko wagi Bella
    w_old = bell_weights(rho_old)[0].numpy()
    w_new = bell_weights(rho_new)[0].numpy()

    if args.model == "dejmps":
        angles = dejmps_angles()
    else:
        model, _ = train_multistart(lambda i, s: StaticVQC(init=i, seed=s), sc, fixed_ages(args.age),
                                    steps=150 if args.quick else 300, lr=0.03, batch=2, n_eval=4)
        angles = model.angles.detach()

    # dokładna symulacja dla wejść po twirlingu
    tw_old = bell_diagonal(dict(zip(BELL_ORDER, w_old))).unsqueeze(0)
    tw_new = bell_diagonal(dict(zip(BELL_ORDER, w_new))).unsqueeze(0)
    gates = rot(angles)
    rho_out, p_exact = run_two_to_one(tw_old, tw_new, gates[0], gates[1], keep=1)
    exact = {k: float(v[0]) for k, v in summarize(rho_out, p_exact, 2).items()}

    backend = get_backend()
    from qiskit import transpile

    ang = angles.numpy()
    acc = {"ZZ": 0.0, "XX": 0.0}
    mis = {"ZZ": 0.0, "XX": 0.0}
    rows = []
    with Timer():
        for (i, bo), (j, bn) in itertools.product(enumerate(BELL_ORDER), repeat=2):
            weight = w_old[i] * w_new[j]
            if weight < 1e-6:
                continue
            for basis in ("ZZ", "XX"):
                qc = build_circuit(ang, PAULI_FOR_BELL[bo], PAULI_FOR_BELL[bn], basis)
                counts = backend.run(transpile(qc, backend), shots=args.shots).result().get_counts()
                a, m = stats_from_counts(counts)
                acc[basis] += weight * a
                mis[basis] += weight * m
                rows.append({"old": bo, "new": bn, "weight": weight, "basis": basis, "P_acc": a, "P_acc_mis": m})

    p_hw = 0.5 * (acc["ZZ"] + acc["XX"])
    qz, qx = mis["ZZ"] / acc["ZZ"], mis["XX"] / acc["XX"]
    r_hw = 1 - float(h2(torch.tensor(qx))) - float(h2(torch.tensor(qz)))
    k_hw = p_hw * max(r_hw, 0) / 2
    print(f"model={args.model} F0={args.F0} wiek={args.age} T2")
    print(f"  dokładnie : p={exact['p_succ']:.4f}  QZ={exact['QZ']:.4f}  QX={exact['QX']:.4f}  K={exact['K']:.4f}")
    print(f"  {type(backend).__name__:10s}: p={p_hw:.4f}  QZ={qz:.4f}  QX={qx:.4f}  K={k_hw:.4f}")
    rows.append({"summary": "exact", **exact})
    rows.append({"summary": type(backend).__name__, "p_succ": p_hw, "QZ": qz, "QX": qx, "r": r_hw, "K": k_hw})
    save(rows, f"e6_{args.model}_age_{args.age}")


if __name__ == "__main__":
    main()

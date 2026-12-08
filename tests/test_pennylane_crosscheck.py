"""Niezależna weryfikacja symulatora: ten sam obwód w PennyLane (default.mixed)."""

import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

qml = pytest.importorskip("pennylane")

from distill.linalg import CNOT, DTYPE, apply_op, batched_kron, rot  # noqa: E402
from distill.noise import PHI_P, age_pair, memory_params, proj  # noqa: E402
from distill.simulate import apply_layer  # noqa: E402


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_pre_measurement_state_matches_pennylane(seed):
    rng = np.random.default_rng(seed)
    angles = rng.uniform(-math.pi, math.pi, size=(2, 4, 3))
    t, T1 = 0.4, 3.0
    gamma, lam = (float(x) for x in memory_params(torch.tensor(t), T1))

    # --- nasz symulator: dwie idealne pary Phi+, starsza postarzona o t
    phi = proj(PHI_P).unsqueeze(0)
    old = age_pair(phi.clone(), torch.tensor([t]), T1)
    rho = batched_kron(old, phi)
    g = rot(torch.tensor(angles))
    rho = apply_layer(rho, g[0])
    rho = apply_op(rho, CNOT, [2, 0], 4)
    rho = apply_op(rho, CNOT, [3, 1], 4)
    rho = apply_layer(rho, g[1])

    # --- PennyLane
    dev = qml.device("default.mixed", wires=4)

    @qml.qnode(dev)
    def circuit():
        for a, b in ((0, 1), (2, 3)):
            qml.Hadamard(a)
            qml.CNOT([a, b])
        for q in (0, 1):
            qml.AmplitudeDamping(gamma, wires=q)
            qml.PhaseDamping(lam, wires=q)
        for q in range(4):
            qml.Rot(*angles[0, q], wires=q)
        qml.CNOT([2, 0])
        qml.CNOT([3, 1])
        for q in range(4):
            qml.Rot(*angles[1, q], wires=q)
        return qml.density_matrix(wires=[0, 1, 2, 3])

    ref = torch.tensor(np.asarray(circuit()), dtype=DTYPE)
    assert torch.allclose(rho[0], ref, atol=1e-10)

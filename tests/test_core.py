"""Testy rdzenia: algebra, szum, LOCC, baseline'y kontra wzory, punkty startowe VQC."""

import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from distill import Scenario  # noqa: E402
from distill.linalg import CNOT, DTYPE, I2, X, Z, apply_op, kron, partial_trace, rot, rx  # noqa: E402
from distill.metrics import bell_weights, fidelity, key_fraction  # noqa: E402
from distill.noise import PHI_P, age_pair, bell_diagonal, generation_state, memory_params, proj  # noqa: E402
from distill.protocols import (  # noqa: E402
    BBPSSW, DEJMPS, DEJMPSWithCutoff, HyperVQC, NoDistill, StaticVQC, tune_cutoff,
)
from distill.simulate import local_cnot, run_two_to_one  # noqa: E402


def rand_rho(n, seed=0):
    g = torch.Generator().manual_seed(seed)
    A = torch.randn(2**n, 2**n, generator=g, dtype=torch.float64) + 1j * torch.randn(2**n, 2**n, generator=g, dtype=torch.float64)
    A = A.to(DTYPE)
    r = A @ A.conj().T
    return (r / torch.trace(r)).unsqueeze(0)


def test_apply_op_matches_kron():
    rho = rand_rho(4)
    U = rot(torch.tensor([0.3, -1.1, 0.7]))
    full = kron(I2, I2, U, I2)
    ref = full @ rho[0] @ full.conj().T
    assert torch.allclose(apply_op(rho, U, [2], 4)[0], ref)
    perm = torch.zeros(16, 16, dtype=DTYPE)
    for i in range(16):
        b = [(i >> (3 - k)) & 1 for k in range(4)]
        b[1] ^= b[3]
        j = sum(bit << (3 - k) for k, bit in enumerate(b))
        perm[j, i] = 1
    assert torch.allclose(apply_op(rho, CNOT, [3, 1], 4)[0], perm @ rho[0] @ perm.T)


def test_partial_trace():
    a, b = rand_rho(2, 1), rand_rho(2, 2)
    ab = torch.kron(a[0], b[0]).unsqueeze(0)
    assert torch.allclose(partial_trace(ab, [0, 1], 4)[0], a[0])
    assert torch.allclose(partial_trace(ab, [2, 3], 4)[0], b[0])


def test_rot_is_pennylane_convention():
    pl = pytest.importorskip("pennylane")
    ang = [0.4, 1.3, -0.8]
    ref = torch.tensor(pl.matrix(pl.Rot(*ang, wires=0)), dtype=DTYPE)
    assert torch.allclose(rot(torch.tensor(ang)), ref)


def test_generation_state_and_werner():
    rho = generation_state(0.8)
    w = bell_weights(rho.unsqueeze(0))[0]
    assert torch.allclose(w, torch.tensor([0.8, 0.2 / 3, 0.2 / 3, 0.2 / 3], dtype=torch.float64))


def test_memory_coherence_decay():
    # |+> na pierwszym kubicie pary: koherencja maleje jak exp(-t/T2)
    plus = torch.tensor([1, 1], dtype=DTYPE) / math.sqrt(2)
    zero = torch.tensor([1, 0], dtype=DTYPE)
    rho = proj(torch.kron(plus, zero)).unsqueeze(0).expand(3, 4, 4).clone()
    t = torch.tensor([0.0, 0.5, 1.0])
    out = age_pair(rho, t, T1_over_T2=10)
    red = partial_trace(out, [0], 2)
    assert torch.allclose(2 * red[:, 0, 1].real, torch.exp(-t), atol=1e-12)
    with pytest.raises(ValueError):
        memory_params(t, 0.3)


def test_locc_guard():
    rho = rand_rho(4)
    with pytest.raises(ValueError):
        local_cnot(rho, 0, 1)  # A1 -> B1 łamie LOCC
    local_cnot(rho, 2, 0)  # w obrębie Alicji: OK


@pytest.mark.parametrize("F", [0.6, 0.75, 0.9, 0.99])
def test_bbpssw_and_dejmps_werner_formula(F):
    sc = Scenario(F0=F)
    ro, rn = sc.pair_states(torch.zeros(1))
    q = (1 - F) / 3
    N = F**2 + 2 * F * q + 5 * q**2
    for proto in (BBPSSW(), DEJMPS(0), DEJMPS(1)):
        o = proto(ro, rn, torch.zeros(1), sc)
        assert abs(fidelity(o.rho).item() - (F**2 + q**2) / N) < 1e-12
        assert abs(o.p.item() - N) < 1e-12


def test_dejmps_bell_diagonal_formula():
    rng = np.random.default_rng(1)
    for _ in range(10):
        A, C, B, D = rng.dirichlet(np.ones(4))  # Phi+, Psi+, Psi-, Phi-
        rho = bell_diagonal({"phi_p": A, "psi_p": C, "psi_m": B, "phi_m": D}).unsqueeze(0)
        N = (A + B) ** 2 + (C + D) ** 2
        o = DEJMPS(0)(rho, rho, None, Scenario())
        w = bell_weights(o.rho)[0].numpy()
        np.testing.assert_allclose(w, [(A * A + B * B) / N, (C * C + D * D) / N, 2 * C * D / N, 2 * A * B / N], atol=1e-12)
        assert abs(o.p.item() - N) < 1e-12


def test_vqc_starts_exactly_at_dejmps():
    sc = Scenario(F0=0.85, T1_over_T2=3)
    ages = torch.linspace(0, 1, 5)
    ro, rn = sc.pair_states(ages)
    ref = DEJMPS(1)(ro, rn, ages, sc)
    for model in (StaticVQC(), HyperVQC(age_scale=1.0)):
        o = model(ro, rn, ages, sc)
        assert torch.allclose(o.rho, ref.rho, atol=1e-12)
        assert torch.allclose(o.p, ref.p, atol=1e-12)


def test_gradients_flow():
    sc = Scenario(F0=0.8)
    ages = torch.rand(8)
    ro, rn = sc.pair_states(ages)
    m = HyperVQC(age_scale=1.0, init="random", seed=3, with_discard=False)
    o = m(ro, rn, ages, sc)
    key_fraction(o.rho).mean().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters())


def test_outputs_are_valid_states_with_noise():
    sc = Scenario(F0=0.85, p_gate=0.02, p_meas=0.02, T1_over_T2=0.5)
    ages = torch.linspace(0, 1.5, 4)
    ro, rn = sc.pair_states(ages)
    for proto in (NoDistill(), BBPSSW(), DEJMPS(1), StaticVQC(init="random", seed=1)):
        o = proto(ro, rn, ages, sc)
        tr = torch.diagonal(o.rho, dim1=-2, dim2=-1).sum(-1)
        assert torch.allclose(tr, torch.ones_like(tr))
        assert (torch.linalg.eigvalsh(o.rho) > -1e-10).all()
        assert ((o.p >= 0) & (o.p <= 1 + 1e-12)).all()


def test_cutoff_policy():
    sc = Scenario(F0=0.85)
    ages = torch.linspace(0, 1.5, 151)
    c = tune_cutoff(sc, ages)
    assert 0 < c < 1.5
    o = DEJMPSWithCutoff(c)(*sc.pair_states(ages), ages, sc)
    assert torch.all(o.p[ages > c] == 1)


def test_fast_depolarize_matches_kraus():
    from distill.noise import depolarize2, depolarize2_kraus

    rho = torch.cat([rand_rho(4, 5), rand_rho(4, 6)])
    for qs in ((0, 2), (3, 1), (2, 0)):
        assert torch.allclose(depolarize2(rho, 0.3, qs, 4), depolarize2_kraus(rho, 0.3, qs, 4), atol=1e-13)

"""Metody bazowe M0-M3: brak destylacji, BBPSSW, DEJMPS, DEJMPS ze świeżą parą jako celem."""

from __future__ import annotations

import math

import torch

from ..linalg import I2, rx
from ..metrics import fidelity
from ..noise import werner
from ..simulate import run_two_to_one
from .base import DistillationProtocol, Outcome

# DEJMPS: Alicja Rx(+pi/2) na obu swoich kubitach, Bob Rx(-pi/2) na obu swoich.
# Kolejność kubitów: 0=A1, 1=B1, 2=A2, 3=B2.
_RA = rx(torch.tensor(math.pi / 2))
_RB = rx(torch.tensor(-math.pi / 2))
DEJMPS_LAYER = torch.stack([_RA, _RB, _RA, _RB])
IDENTITY_LAYER = torch.stack([I2] * 4)


class NoDistill(DistillationProtocol):
    """M0: nie czekamy na drugą parę, każda świeża para trafia od razu do użycia."""

    name = "M0_no_distill"

    def __call__(self, rho_old, rho_new, ages, sc):
        p = torch.ones(rho_new.shape[0], dtype=torch.float64)
        return Outcome(rho_new, p, pairs_consumed=1)


class BBPSSW(DistillationProtocol):
    """M1: twirling obu par do stanu Wernera, dwustronny CNOT, postselekcja zgodnych wyników."""

    name = "M1_BBPSSW"

    def __call__(self, rho_old, rho_new, ages, sc):
        w_old = werner(fidelity(rho_old))
        w_new = werner(fidelity(rho_new))
        rho, p = run_two_to_one(w_old, w_new, None, None, keep=0, p_gate=sc.p_gate, p_meas=sc.p_meas)
        return Outcome(rho, p, pairs_consumed=2)


class DEJMPS(DistillationProtocol):
    """M2 (keep=0) / M3 (keep=1): protokół DEJMPS.

    keep=0 zachowuje starszą parę (kolejność generacji, bez wiedzy o wieku),
    keep=1 zachowuje świeżą parę - prosta heurystyka korzystająca z wiedzy o wieku.
    """

    def __init__(self, keep: int = 0):
        self.keep = keep
        self.name = "M2_DEJMPS" if keep == 0 else "M3_DEJMPS_fresh_target"
        self.uses_age = keep == 1

    def __call__(self, rho_old, rho_new, ages, sc):
        rho, p = run_two_to_one(
            rho_old, rho_new, DEJMPS_LAYER, None, keep=self.keep, p_gate=sc.p_gate, p_meas=sc.p_meas
        )
        return Outcome(rho, p, pairs_consumed=2)


def all_baselines() -> list[DistillationProtocol]:
    return [NoDistill(), BBPSSW(), DEJMPS(keep=0), DEJMPS(keep=1)]


class DEJMPSWithCutoff(DistillationProtocol):
    """M3c: DEJMPS, ale gdy starsza para czekała dłużej niż `cutoff`, zostaje odrzucona,
    a do użycia trafia sama świeża para (koszt: obie wygenerowane pary).

    To ręczny odpowiednik polityki, którą może odkryć model warunkowany wiekiem.
    """

    name = "M3c_DEJMPS_cutoff"
    uses_age = True

    def __init__(self, cutoff: float):
        self.cutoff = float(cutoff)

    def __call__(self, rho_old, rho_new, ages, sc):
        d = DEJMPS(keep=1)(rho_old, rho_new, ages, sc)
        drop = (ages > self.cutoff)
        rho = torch.where(drop.reshape(-1, 1, 1), rho_new, d.rho)
        p = torch.where(drop, torch.ones_like(d.p), d.p)
        return Outcome(rho, p, pairs_consumed=2)


def tune_cutoff(sc, ages: torch.Tensor, weights: torch.Tensor | None = None, grid: torch.Tensor | None = None) -> float:
    """Najlepszy próg wieku dla M3c na podanym rozkładzie wieku (przeszukiwanie siatki)."""
    from ..metrics import key_bits, key_fraction

    if grid is None:
        hi = float(ages.max()) if len(ages) else 1.0
        grid = torch.cat([torch.linspace(0, hi, 61), torch.tensor([float("inf")])])
    if weights is None:
        weights = torch.full_like(ages, 1.0 / len(ages))
    rho_old, rho_new = sc.pair_states(ages)
    d = DEJMPS(keep=1)(rho_old, rho_new, ages, sc)
    k_dist = key_bits(d.p, key_fraction(d.rho), 2)
    k_drop = key_bits(torch.ones_like(d.p), key_fraction(rho_new), 2)
    best, best_k = float("inf"), -1.0
    for c in grid:
        k = float(torch.where(ages > c, k_drop, k_dist) @ weights)
        if k > best_k + 1e-12:
            best, best_k = float(c), k
    return best

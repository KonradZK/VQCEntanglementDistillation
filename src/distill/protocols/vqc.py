"""Wariacyjne obwody destylacji M4 i M5.

Ansatz (na każdym z 4 kubitów osobne kąty):
    warstwa Rot -> dwustronny CNOT (świeża para = cel) -> warstwa Rot -> pomiar Z starszej pary
Parametry: (2 warstwy, 4 kubity, 3 kąty) = 24 liczby; Alicja ma kubity 0, 2, Bob 1, 3.
Punkt startowy 'dejmps' odtwarza dokładnie metodę M3.
"""

from __future__ import annotations

import math

import torch
from torch import nn

from ..linalg import RDTYPE, rot
from ..simulate import run_two_to_one
from .base import DistillationProtocol, Outcome

N_PARAMS = 24
KEEP = 1  # zachowujemy świeżą parę, tak jak M3


def dejmps_angles() -> torch.Tensor:
    """Kąty Rot, które dają DEJMPS: Rx(theta) = Rot(pi/2, theta, -pi/2) (z dokładnością do fazy)."""
    a = torch.zeros(2, 4, 3, dtype=RDTYPE)
    for q, sign in ((0, 1), (2, 1), (1, -1), (3, -1)):  # Alicja +pi/2, Bob -pi/2
        a[0, q] = torch.tensor([math.pi / 2, sign * math.pi / 2, -math.pi / 2])
    return a  # druga warstwa = identyczność


def initial_angles(init: str, seed: int = 0) -> torch.Tensor:
    """Punkty startowe: 'dejmps' (= M3), 'zcheck' (bez rotacji: sam test ZZ), 'random'."""
    if init == "dejmps":
        return dejmps_angles()
    if init == "zcheck":
        return torch.zeros(2, 4, 3, dtype=RDTYPE)
    if init == "random":
        g = torch.Generator().manual_seed(seed)
        return (torch.rand(2, 4, 3, generator=g, dtype=RDTYPE) * 2 - 1) * math.pi
    raise ValueError(init)


def run_vqc(angles: torch.Tensor, rho_old, rho_new, sc) -> Outcome:
    """angles: (2, 4, 3) albo (B, 2, 4, 3)."""
    gates = rot(angles)  # (..., 2, 4, 2, 2)
    layer1, layer2 = gates[..., 0, :, :, :], gates[..., 1, :, :, :]
    rho, p = run_two_to_one(rho_old, rho_new, layer1, layer2, keep=KEEP, p_gate=sc.p_gate, p_meas=sc.p_meas)
    return Outcome(rho, p, pairs_consumed=2)


class StaticVQC(nn.Module, DistillationProtocol):
    """M4: jeden zestaw kątów dla wszystkich par (styl LOCCNet, bez wiedzy o wieku)."""

    name = "M4_VQC_static"
    uses_age = False

    def __init__(self, init: str = "dejmps", seed: int | None = None):
        nn.Module.__init__(self)
        self.angles = nn.Parameter(initial_angles(init, seed or 0))

    def forward(self, rho_old, rho_new, ages, sc) -> Outcome:
        return run_vqc(self.angles, rho_old, rho_new, sc)

    __call__ = nn.Module.__call__


class BinnedVQC(nn.Module, DistillationProtocol):
    """M5 v1: osobne kąty dla każdego przedziału wieku Δt/T2."""

    name = "M5_VQC_age_binned"
    uses_age = True

    def __init__(self, edges: torch.Tensor, init: str = "dejmps", seed: int = 0):
        nn.Module.__init__(self)
        self.register_buffer("edges", edges.to(RDTYPE))  # wewnętrzne granice przedziałów
        n_bins = len(edges) + 1
        self.angles = nn.Parameter(initial_angles(init, seed).expand(n_bins, 2, 4, 3).clone())

    def forward(self, rho_old, rho_new, ages, sc) -> Outcome:
        idx = torch.bucketize(ages.to(RDTYPE), self.edges)
        return run_vqc(self.angles[idx], rho_old, rho_new, sc)

    __call__ = nn.Module.__call__


class HyperVQC(nn.Module, DistillationProtocol):
    """M5 v2: hipersieć g_phi (MLP 1 -> hidden -> 24) liczy kąty z wieku pary.

    Dodatkowo model uczy się progu wieku, powyżej którego odrzuca starą parę - ta sama
    opcja, którą ma ręczna polityka M3c, więc porównanie M5 z M3c jest uczciwe.

    Wyjście jest poprawką do kątów startowych (domyślnie DEJMPS); ostatnia warstwa
    startuje od zera, więc przed treningiem model jest dokładnie metodą startową.
    """

    name = "M5_VQC_hypernet"
    uses_age = True

    def __init__(self, hidden: int = 16, age_scale: float = 1.0, init: str = "dejmps", seed: int = 0,
                 with_discard: bool = True, sharpness: float = 10.0):
        nn.Module.__init__(self)
        torch.manual_seed(seed)
        self.age_scale = age_scale
        self.with_discard = with_discard
        self.sharpness = sharpness
        self.net = nn.Sequential(nn.Linear(1, hidden), nn.Tanh(), nn.Linear(hidden, N_PARAMS)).to(RDTYPE)
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        # Decyzja "odrzuć" = uczony próg wieku: sigmoid(s * (x - c)). Monotoniczna w wieku
        # (starsza para nigdy nie jest lepsza od młodszej), co chroni trening przed
        # minimum "zawsze odrzucaj". Start: próg za końcem typowego zakresu wieku.
        if with_discard:
            self.cut = nn.Parameter(torch.tensor(1.0, dtype=RDTYPE))
        self.register_buffer("base", initial_angles(init, seed))

    def _x(self, ages: torch.Tensor) -> torch.Tensor:
        return (ages.to(RDTYPE) / self.age_scale).reshape(-1, 1)

    def angles_for(self, ages: torch.Tensor) -> torch.Tensor:
        return self.base + self.net(self._x(ages)).reshape(-1, 2, 4, 3)

    def discard_prob(self, ages: torch.Tensor) -> torch.Tensor:
        """Prawdopodobieństwo decyzji "odrzuć starą parę, użyj samej świeżej"."""
        if not self.with_discard:
            return torch.zeros(ages.shape[0], dtype=RDTYPE)
        return torch.sigmoid(self.sharpness * (self._x(ages)[:, 0] - self.cut))

    @property
    def cutoff_age(self) -> float:
        """Nauczony próg wieku (w jednostkach T2)."""
        return float(self.cut.detach()) * self.age_scale if self.with_discard else float("inf")

    def forward(self, rho_old, rho_new, ages, sc) -> Outcome:
        out = run_vqc(self.angles_for(ages), rho_old, rho_new, sc)
        if not self.with_discard:
            return out
        d = self.discard_prob(ages)
        if self.training:  # miękka decyzja: koszt mieszany w train()
            ones = torch.ones_like(out.p)
            out.discard_weight = d
            out.alt = Outcome(rho_new, ones, pairs_consumed=2)
            return out
        drop = d > 0.5  # ewaluacja: twarda decyzja
        rho = torch.where(drop.reshape(-1, 1, 1), rho_new, out.rho)
        p = torch.where(drop, torch.ones_like(out.p), out.p)
        return Outcome(rho, p, pairs_consumed=2)

    __call__ = nn.Module.__call__

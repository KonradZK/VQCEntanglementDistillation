"""Scenariusz łącza: parametry fizyczne, losowanie wieku pary, budowa stanów wejściowych."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import torch

from .linalg import RDTYPE
from .noise import age_pair, generation_state


@dataclass(frozen=True)
class Scenario:
    """Parametry jednego łącza Alicja-Bob.

    F0          wierność pary tuż po wygenerowaniu
    z_bias      udział błędów Z w szumie generacji (1/3 = Werner)
    T1_over_T2  stosunek T1/T2 pamięci (>= 0.5); duży => dominuje dephasing
    tau         długość jednego slotu (próby generacji) w jednostkach T2
    p_gen       prawdopodobieństwo sukcesu jednej próby generacji
    p_gate      depolaryzacja po każdym lokalnym CNOT
    p_meas      prawdopodobieństwo odwrócenia wyniku pomiaru
    """

    F0: float = 0.9
    z_bias: float = 1 / 3
    T1_over_T2: float = 10.0
    tau: float = 0.01
    p_gen: float = 0.1
    p_gate: float = 0.0
    p_meas: float = 0.0

    def replace(self, **kw) -> "Scenario":
        d = asdict(self)
        d.update(kw)
        return Scenario(**d)

    # --- wiek pary ----------------------------------------------------------------
    def sample_ages(self, n: int, rng: np.random.Generator) -> torch.Tensor:
        """Wiek starszej pary: k ~ Geom(p_gen) slotów czekania na drugą parę, wiek = k * tau."""
        k = rng.geometric(self.p_gen, size=n)
        return torch.tensor(k * self.tau, dtype=RDTYPE)

    def age_distribution(self, mass: float = 0.999, kmax: int = 4000) -> tuple[torch.Tensor, torch.Tensor]:
        """Dokładny rozkład wieku (ucięty na kwantylu `mass`) do liczenia wartości oczekiwanych.

        Zwraca (wiek, waga), wagi sumują się do 1. Dla dużej liczby punktów
        stosuje grupowanie, aby ograniczyć koszt obliczeń.
        """
        p = self.p_gen
        k_hi = int(min(kmax, np.ceil(np.log(1 - mass) / np.log(1 - p)))) if p < 1 else 1
        k = np.arange(1, max(k_hi, 1) + 1)
        w = (1 - p) ** (k - 1) * p
        if len(k) > 200:  # grupowanie na 200 przedziałów o równej masie
            edges = np.linspace(0, len(k), 201).astype(int)
            k_new, w_new = [], []
            for a, b in zip(edges[:-1], edges[1:]):
                if b > a:
                    ww = w[a:b]
                    k_new.append(np.sum(k[a:b] * ww) / ww.sum())
                    w_new.append(ww.sum())
            k, w = np.array(k_new), np.array(w_new)
        w = w / w.sum()
        return torch.tensor(k * self.tau, dtype=RDTYPE), torch.tensor(w, dtype=RDTYPE)

    # --- stany --------------------------------------------------------------------
    def fresh_pair(self) -> torch.Tensor:
        return generation_state(self.F0, self.z_bias)

    def pair_states(self, ages: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """(starsza para po czasie `ages`, świeża para), obie o kształcie (B, 4, 4)."""
        B = ages.shape[0]
        rho0 = self.fresh_pair().expand(B, 4, 4).clone()
        rho_old = age_pair(rho0, ages, self.T1_over_T2)
        return rho_old, rho0

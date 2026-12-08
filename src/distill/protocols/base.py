"""Wspólny interfejs wszystkich metod M0-M5."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from ..scenario import Scenario


@dataclass
class Outcome:
    rho: torch.Tensor  # (B, 4, 4) znormalizowany stan zachowanej pary
    p: torch.Tensor  # (B,) prawdopodobieństwo sukcesu
    pairs_consumed: int  # ile wygenerowanych par zużywa jedna próba
    # Tylko w trakcie treningu polityk z decyzją "odrzuć": miękka waga odrzucenia (B,)
    # i wynik alternatywnej gałęzi. Koszt liczony jest jako (1-d) K(główna) + d K(alt).
    discard_weight: torch.Tensor | None = None
    alt: "Outcome | None" = None


class DistillationProtocol:
    """Każda metoda: (starsza para, świeża para, wiek, scenariusz) -> Outcome."""

    name: str = "base"
    uses_age: bool = False

    def __call__(self, rho_old: torch.Tensor, rho_new: torch.Tensor, ages: torch.Tensor, sc: Scenario) -> Outcome:
        raise NotImplementedError

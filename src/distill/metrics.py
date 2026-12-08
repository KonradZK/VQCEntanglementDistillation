"""Metryki jakości pary: wierność, stopy błędów QBER, udział klucza r i bity klucza K."""

from __future__ import annotations

import torch

from .linalg import RDTYPE, X, Z, kron
from .noise import BELL, BELL_ORDER

_XX = kron(X, X)
_ZZ = kron(Z, Z)


def expval(rho: torch.Tensor, op: torch.Tensor) -> torch.Tensor:
    return torch.einsum("bij,ji->b", rho, op).real


def bell_weights(rho: torch.Tensor) -> torch.Tensor:
    """Wagi stanów Bella (B, 4) w kolejności Phi+, Psi+, Psi-, Phi-."""
    cols = [torch.einsum("i,bij,j->b", BELL[n].conj(), rho, BELL[n]).real for n in BELL_ORDER]
    return torch.stack(cols, -1)


def fidelity(rho: torch.Tensor) -> torch.Tensor:
    """Wierność z |Phi+>."""
    return bell_weights(rho)[..., 0]


def best_bell_fidelity(rho: torch.Tensor) -> torch.Tensor:
    """Wierność z najbliższym stanem Bella (lokalna korekcja Pauliego jest darmowa)."""
    return bell_weights(rho).max(-1).values


def qber(rho: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """(Q_X, Q_Z): prawdopodobieństwo niezgodnych wyników w bazach X i Z."""
    return (1 - expval(rho, _XX)) / 2, (1 - expval(rho, _ZZ)) / 2


def h2(q: torch.Tensor) -> torch.Tensor:
    """Entropia binarna z bezpiecznym obcięciem brzegów."""
    q = q.clamp(1e-12, 1 - 1e-12)
    return -(q * torch.log2(q) + (1 - q) * torch.log2(1 - q))


def key_fraction(rho: torch.Tensor) -> torch.Tensor:
    """Asymptotyczny udział tajnego klucza BBM92: r = 1 - h(Q_X) - h(Q_Z) (może być < 0)."""
    qx, qz = qber(rho)
    return 1 - h2(qx) - h2(qz)


def key_bits(p: torch.Tensor, r: torch.Tensor, pairs_consumed: int) -> torch.Tensor:
    """K: bity klucza na wygenerowaną parę."""
    return p * r.clamp_min(0) / pairs_consumed


def key_bits_smooth(p: torch.Tensor, r: torch.Tensor, pairs_consumed: int, beta: float = 30.0) -> torch.Tensor:
    """Gładki zastępnik K do treningu: max(r, 0) -> softplus_beta(r)."""
    return p * torch.nn.functional.softplus(r, beta=beta) / pairs_consumed


def summarize(rho: torch.Tensor, p: torch.Tensor, pairs_consumed: int) -> dict[str, torch.Tensor]:
    r = key_fraction(rho)
    qx, qz = qber(rho)
    return {
        "F": fidelity(rho),
        "F_best": best_bell_fidelity(rho),
        "p_succ": p.to(RDTYPE),
        "QX": qx,
        "QZ": qz,
        "r": r,
        "K": key_bits(p, r, pairs_consumed),
    }

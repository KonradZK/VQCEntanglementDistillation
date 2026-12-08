"""Dokładna symulacja protokołu destylacji 2 -> 1 na macierzach gęstości (4 kubity).

Kolejność kubitów: 0 = A1, 1 = B1 (para 1, starsza), 2 = A2, 3 = B2 (para 2, świeża).
Alicja ma kubity (0, 2), Bob (1, 3). Jedyne bramki dwukubitowe to CNOT wewnątrz
węzła, co gwarantuje ograniczenie LOCC.
"""

from __future__ import annotations

import torch

from .linalg import CNOT, DTYPE, apply_op, basis_projector, batched_kron, partial_trace
from .noise import bitflip, depolarize2

N = 4
ALICE = (0, 2)
BOB = (1, 3)
ACCEPT_EQUAL = ((0, 0), (1, 1))


def local_cnot(rho: torch.Tensor, control: int, target: int, p_gate: float = 0.0) -> torch.Tensor:
    """CNOT w obrębie jednego węzła (+ opcjonalna depolaryzacja). Odmawia bramek między węzłami."""
    if {control, target} not in ({0, 2}, {1, 3}):
        raise ValueError(f"CNOT({control}->{target}) łamie LOCC: kubity w różnych węzłach")
    rho = apply_op(rho, CNOT, [control, target], N)
    return depolarize2(rho, p_gate, (control, target), N)


def apply_layer(rho: torch.Tensor, gates: torch.Tensor) -> torch.Tensor:
    """Warstwa bramek jednokubitowych. gates: (4, 2, 2) albo (B, 4, 2, 2)."""
    for q in range(N):
        U = gates[..., q, :, :]
        rho = apply_op(rho, U, [q], N)
    return rho


def run_two_to_one(
    rho_old: torch.Tensor,
    rho_new: torch.Tensor,
    layer1: torch.Tensor | None,
    layer2: torch.Tensor | None,
    keep: int,
    p_gate: float = 0.0,
    p_meas: float = 0.0,
    accept=ACCEPT_EQUAL,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Jedna runda destylacji: rotacje -> dwustronny CNOT -> rotacje -> pomiar -> postselekcja.

    keep = 0: zostaje para 1 (starsza), mierzona jest para 2.
    keep = 1: zostaje para 2 (świeża), mierzona jest para 1.
    Zwraca (znormalizowany stan zachowanej pary (B, 4, 4), p_succ (B,)).
    """
    rho = batched_kron(rho_old, rho_new)
    if layer1 is not None:
        rho = apply_layer(rho, layer1)
    if keep == 0:
        rho = local_cnot(rho, 0, 2, p_gate)
        rho = local_cnot(rho, 1, 3, p_gate)
        measured, kept = (2, 3), (0, 1)
    elif keep == 1:
        rho = local_cnot(rho, 2, 0, p_gate)
        rho = local_cnot(rho, 3, 1, p_gate)
        measured, kept = (0, 1), (2, 3)
    else:
        raise ValueError("keep musi być 0 albo 1")
    if layer2 is not None:
        rho = apply_layer(rho, layer2)
    for q in measured:
        rho = bitflip(rho, p_meas, q, N)

    acc = torch.zeros_like(rho)
    for bits in accept:
        acc = acc + apply_op(rho, basis_projector(bits), list(measured), N)
    out = partial_trace(acc, kept, N)
    p = torch.diagonal(out, dim1=-2, dim2=-1).sum(-1).real
    out = out / p.clamp_min(1e-15).to(DTYPE).reshape(-1, 1, 1)
    return out, p

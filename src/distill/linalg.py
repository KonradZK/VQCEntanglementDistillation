"""Narzędzia algebry liniowej dla małych, batchowanych macierzy gęstości.

Konwencje:
- macierz gęstości n kubitów ma kształt (B, 2**n, 2**n), gdzie B to wymiar batcha,
- kubit 0 jest najbardziej znaczący (jak w np.kron / PennyLane),
- wszystkie tensory są typu complex128, aby gradienty i porównania były dokładne.
"""

from __future__ import annotations

import string
from typing import Sequence

import torch

DTYPE = torch.complex128
RDTYPE = torch.float64

I2 = torch.eye(2, dtype=DTYPE)
X = torch.tensor([[0, 1], [1, 0]], dtype=DTYPE)
Y = torch.tensor([[0, -1j], [1j, 0]], dtype=DTYPE)
Z = torch.tensor([[1, 0], [0, -1]], dtype=DTYPE)
PAULIS = (I2, X, Y, Z)

CNOT = torch.tensor(
    [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]], dtype=DTYPE
)


def kron(*mats: torch.Tensor) -> torch.Tensor:
    """Iloczyn Kroneckera macierzy bez batcha."""
    out = mats[0]
    for m in mats[1:]:
        out = torch.kron(out, m)
    return out


def batched_kron(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Iloczyn Kroneckera dwóch batchy macierzy: (B, m, m) x (B, k, k) -> (B, mk, mk)."""
    B, m, _ = a.shape
    k = b.shape[-1]
    return torch.einsum("bij,bkl->bikjl", a, b).reshape(B, m * k, m * k)


def _letters(n: int, offset: int) -> list[str]:
    return list(string.ascii_letters[offset : offset + n])


def apply_op(rho: torch.Tensor, op: torch.Tensor, qubits: Sequence[int], n: int) -> torch.Tensor:
    """Zwraca op · rho · op† dla operatora działającego na wybranych kubitach.

    rho: (B, 2**n, 2**n); op: (2**k, 2**k) albo batchowany (B, 2**k, 2**k).
    Operator nie musi być unitarny (np. operator Krausa albo projektor).
    """
    B = rho.shape[0]
    k = len(qubits)
    batched_op = op.dim() == 3
    t = rho.reshape([B] + [2] * (2 * n))
    o = op.reshape(([B] if batched_op else []) + [2] * (2 * k))

    row = _letters(n, 0)
    col = _letters(n, n)
    new = _letters(k, 2 * n)
    z = "Z"

    # lewe mnożenie: op · rho
    o_idx = (z if batched_op else "") + "".join(new) + "".join(row[q] for q in qubits)
    r_idx = z + "".join(row) + "".join(col)
    out_row = row.copy()
    for i, q in enumerate(qubits):
        out_row[q] = new[i]
    out_idx = z + "".join(out_row) + "".join(col)
    t = torch.einsum(f"{o_idx},{r_idx}->{out_idx}", o, t)

    # prawe mnożenie: (op · rho) · op†  ==  sum conj(op)[new_col, col_q] ...
    new2 = _letters(k, 2 * n + k)
    oc_idx = (z if batched_op else "") + "".join(new2) + "".join(col[q] for q in qubits)
    r_idx = z + "".join(out_row) + "".join(col)
    out_col = col.copy()
    for i, q in enumerate(qubits):
        out_col[q] = new2[i]
    out_idx = z + "".join(out_row) + "".join(out_col)
    t = torch.einsum(f"{oc_idx},{r_idx}->{out_idx}", o.conj(), t)
    return t.reshape(B, 2**n, 2**n)


def apply_kraus(rho: torch.Tensor, kraus: Sequence[torch.Tensor], qubits: Sequence[int], n: int) -> torch.Tensor:
    """Kanał kwantowy zadany operatorami Krausa (każdy może być batchowany)."""
    out = torch.zeros_like(rho)
    for K in kraus:
        out = out + apply_op(rho, K, qubits, n)
    return out


def partial_trace(rho: torch.Tensor, keep: Sequence[int], n: int) -> torch.Tensor:
    """Ślad częściowy: zostawia kubity z listy keep (w podanej kolejności rosnącej)."""
    B = rho.shape[0]
    keep = sorted(keep)
    t = rho.reshape([B] + [2] * (2 * n))
    row = _letters(n, 0)
    col = _letters(n, n)
    for q in range(n):
        if q not in keep:
            col[q] = row[q]  # wspólny indeks => ślad
    out = "Z" + "".join(row[q] for q in keep) + "".join(col[q] for q in keep)
    t = torch.einsum("Z" + "".join(row) + "".join(col) + "->" + out, t)
    d = 2 ** len(keep)
    return t.reshape(B, d, d)


def basis_projector(bits: Sequence[int]) -> torch.Tensor:
    """Projektor |b1 b2 ...><b1 b2 ...| w bazie obliczeniowej."""
    k = len(bits)
    idx = int("".join(str(b) for b in bits), 2)
    P = torch.zeros(2**k, 2**k, dtype=DTYPE)
    P[idx, idx] = 1.0
    return P


def rz(phi: torch.Tensor) -> torch.Tensor:
    """RZ(phi) = diag(e^{-i phi/2}, e^{i phi/2}); phi dowolnego kształtu (...)."""
    phi = phi.to(RDTYPE)
    e = torch.exp(-0.5j * phi.to(DTYPE))
    zero = torch.zeros_like(e)
    return torch.stack([torch.stack([e, zero], -1), torch.stack([zero, e.conj()], -1)], -2)


def ry(theta: torch.Tensor) -> torch.Tensor:
    theta = theta.to(RDTYPE)
    c = torch.cos(theta / 2).to(DTYPE)
    s = torch.sin(theta / 2).to(DTYPE)
    return torch.stack([torch.stack([c, -s], -1), torch.stack([s, c], -1)], -2)


def rx(theta: torch.Tensor) -> torch.Tensor:
    theta = theta.to(RDTYPE)
    c = torch.cos(theta / 2).to(DTYPE)
    s = torch.sin(theta / 2).to(DTYPE)
    return torch.stack([torch.stack([c, -1j * s], -1), torch.stack([-1j * s, c], -1)], -2)


def rot(angles: torch.Tensor) -> torch.Tensor:
    """Bramka Rot(phi, theta, omega) = RZ(omega) RY(theta) RZ(phi) (konwencja PennyLane).

    angles: (..., 3) -> (..., 2, 2)
    """
    phi, theta, omega = angles[..., 0], angles[..., 1], angles[..., 2]
    return rz(omega) @ ry(theta) @ rz(phi)

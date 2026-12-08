"""Model szumu: stan po generacji pary, szum pamięci zależny od czasu, szum operacji.

Czas jest mierzony w jednostkach T2 (T2 = 1). Stosunek T1/T2 jest parametrem; musi
być >= 0.5, bo fizycznie T2 <= 2*T1.
"""

from __future__ import annotations

import math

import torch

from .linalg import DTYPE, PAULIS, RDTYPE, X, apply_kraus, kron

# --- stany Bella (kolejność: Phi+, Psi+, Psi-, Phi-) -------------------------------
_s = 1 / math.sqrt(2)
PHI_P = torch.tensor([_s, 0, 0, _s], dtype=DTYPE)
PHI_M = torch.tensor([_s, 0, 0, -_s], dtype=DTYPE)
PSI_P = torch.tensor([0, _s, _s, 0], dtype=DTYPE)
PSI_M = torch.tensor([0, _s, -_s, 0], dtype=DTYPE)
BELL = {"phi_p": PHI_P, "psi_p": PSI_P, "psi_m": PSI_M, "phi_m": PHI_M}
BELL_ORDER = ("phi_p", "psi_p", "psi_m", "phi_m")


def proj(v: torch.Tensor) -> torch.Tensor:
    return torch.outer(v, v.conj())


def bell_diagonal(weights: dict[str, float]) -> torch.Tensor:
    """Stan diagonalny w bazie Bella z podanymi wagami (muszą sumować się do 1)."""
    rho = torch.zeros(4, 4, dtype=DTYPE)
    for name, w in weights.items():
        rho = rho + w * proj(BELL[name])
    return rho


def generation_state(F: float, z_bias: float = 1 / 3) -> torch.Tensor:
    """Para tuż po wygenerowaniu.

    Błąd X (bit-flip) daje Psi+, Y daje Psi-, Z (phase-flip) daje Phi-.
    z_bias to udział błędów Z w całym szumie: 1/3 => stan Wernera,
    bliżej 1 => szum zdominowany przez dephasing.
    """
    q = 1.0 - F
    pz = q * z_bias
    px = py = q * (1 - z_bias) / 2
    return bell_diagonal({"phi_p": F, "psi_p": px, "psi_m": py, "phi_m": pz})


def werner(F: torch.Tensor) -> torch.Tensor:
    """Batch stanów Wernera o wierności F (B,) -> (B, 4, 4)."""
    F = F.to(RDTYPE).reshape(-1, 1, 1).to(DTYPE)
    P = proj(PHI_P)
    I4 = torch.eye(4, dtype=DTYPE)
    return F * P + (1 - F) / 3 * (I4 - P)


# --- szum pamięci ------------------------------------------------------------------

def memory_params(t: torch.Tensor, T1_over_T2: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Parametry (gamma, lambda) amplitude damping i phase damping po czasie t (w T2).

    Całkowity zanik koherencji to exp(-t/T2); amplitude damping odpowiada za
    exp(-t/(2 T1)), resztę dokłada czysty dephasing.
    """
    if T1_over_T2 < 0.5:
        raise ValueError("T1/T2 >= 0.5 is required (physically T2 <= 2 T1).")
    t = t.to(RDTYPE)
    gamma = 1 - torch.exp(-t / T1_over_T2)
    rate_phi = 1.0 - 1.0 / (2 * T1_over_T2)  # 1/T_phi w jednostkach 1/T2
    lam = 1 - torch.exp(-2 * t * rate_phi)
    return gamma, lam


def _ad_kraus(gamma: torch.Tensor) -> list[torch.Tensor]:
    g = gamma.to(DTYPE)
    one = torch.ones_like(g)
    zero = torch.zeros_like(g)
    K0 = torch.stack([torch.stack([one, zero], -1), torch.stack([zero, torch.sqrt(1 - g)], -1)], -2)
    K1 = torch.stack([torch.stack([zero, torch.sqrt(g)], -1), torch.stack([zero, zero], -1)], -2)
    return [K0, K1]


def _pd_kraus(lam: torch.Tensor) -> list[torch.Tensor]:
    l = lam.to(DTYPE)
    one = torch.ones_like(l)
    zero = torch.zeros_like(l)
    K0 = torch.stack([torch.stack([one, zero], -1), torch.stack([zero, torch.sqrt(1 - l)], -1)], -2)
    K1 = torch.stack([torch.stack([zero, zero], -1), torch.stack([zero, torch.sqrt(l)], -1)], -2)
    return [K0, K1]


def age_pair(rho_pair: torch.Tensor, t: torch.Tensor, T1_over_T2: float) -> torch.Tensor:
    """Starzenie pary w pamięci: oba kubity (Alicji i Boba) dostają ten sam kanał T1/T2.

    rho_pair: (B, 4, 4); t: (B,) czas oczekiwania w jednostkach T2.
    """
    gamma, lam = memory_params(t, T1_over_T2)
    ad, pd = _ad_kraus(gamma), _pd_kraus(lam)
    for q in (0, 1):
        rho_pair = apply_kraus(rho_pair, ad, [q], 2)
        rho_pair = apply_kraus(rho_pair, pd, [q], 2)
    return rho_pair


# --- szum operacji lokalnych -------------------------------------------------------

_PAULI2 = [kron(a, b) for a in PAULIS for b in PAULIS]


def depolarize2(rho: torch.Tensor, p: float, qubits: tuple[int, int], n: int) -> torch.Tensor:
    """Dwukubitowa depolaryzacja: (1-p) rho + p * (I/4 ⊗ Tr_q rho).

    Liczona bezpośrednio przez ślad częściowy (szybko), zamiast sumy 16 operatorów Pauliego.
    """
    if p <= 0:
        return rho
    import string

    B = rho.shape[0]
    a, b = qubits
    L = string.ascii_letters
    row, col = list(L[:n]), list(L[n : 2 * n])
    t = rho.reshape([B] + [2] * (2 * n))
    # ślad po kubitach a, b
    col_tr = col.copy()
    col_tr[a], col_tr[b] = row[a], row[b]
    keep_r = [row[q] for q in range(n) if q not in (a, b)]
    keep_c = [col[q] for q in range(n) if q not in (a, b)]
    red = torch.einsum("Z" + "".join(row) + "".join(col_tr) + "->Z" + "".join(keep_r) + "".join(keep_c), t)
    # I/4 na kubitach a, b
    eye = torch.eye(2, dtype=rho.dtype)
    ra, rb, ca, cb = L[2 * n], L[2 * n + 1], L[2 * n + 2], L[2 * n + 3]
    out_r, out_c = row.copy(), col.copy()
    out_r[a], out_r[b], out_c[a], out_c[b] = ra, rb, ca, cb
    twirl = torch.einsum(
        "Z" + "".join(keep_r) + "".join(keep_c) + f",{ra}{ca},{rb}{cb}->Z" + "".join(out_r) + "".join(out_c),
        red, eye, eye,
    ) / 4
    return (1 - p) * rho + p * twirl.reshape(B, 2**n, 2**n)


def depolarize2_kraus(rho: torch.Tensor, p: float, qubits: tuple[int, int], n: int) -> torch.Tensor:
    """Wersja wzorcowa przez 16 operatorów Pauliego (wolna; używana w testach)."""
    twirl = apply_kraus(rho, [P / 4 for P in _PAULI2], list(qubits), n)
    return (1 - p) * rho + p * twirl


def bitflip(rho: torch.Tensor, p: float, qubit: int, n: int) -> torch.Tensor:
    """Odwrócenie wyniku pomiaru w bazie Z z prawdopodobieństwem p."""
    if p <= 0:
        return rho
    from .linalg import apply_op

    return (1 - p) * rho + p * apply_op(rho, X, [qubit], n)

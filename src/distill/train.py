"""Trening metod wariacyjnych i ewaluacja dowolnych protokołów."""

from __future__ import annotations

import time
from typing import Callable

import numpy as np
import torch

from .linalg import RDTYPE
from .metrics import key_bits_smooth, key_fraction, summarize
from .protocols.base import DistillationProtocol
from .scenario import Scenario

AgeSampler = Callable[[int, np.random.Generator], torch.Tensor]


def uniform_ages(lo: float, hi: float) -> AgeSampler:
    def sample(n: int, rng: np.random.Generator) -> torch.Tensor:
        return torch.tensor(rng.uniform(lo, hi, size=n), dtype=RDTYPE)

    return sample


def fixed_ages(value: float) -> AgeSampler:
    def sample(n: int, rng: np.random.Generator) -> torch.Tensor:
        return torch.full((n,), float(value), dtype=RDTYPE)

    return sample


def geometric_ages(sc: Scenario) -> AgeSampler:
    return sc.sample_ages


def train(
    model: torch.nn.Module,
    sc: Scenario,
    sampler: AgeSampler,
    steps: int = 300,
    batch: int = 64,
    lr: float = 0.03,
    beta: float = 30.0,
    beta_start: float = 3.0,
    seed: int = 0,
    log_every: int = 0,
) -> list[dict]:
    """Minimalizuje -E[K_smooth] po rozkładzie wieku. Zwraca historię (krok, koszt).

    beta rośnie geometrycznie od beta_start do beta: na początku koszt jest gładki
    (gradient istnieje także tam, gdzie klucz jest zerowy), na końcu bliski prawdziwemu K.
    """
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    model.train()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    history = []
    t0 = time.time()
    for step in range(steps):
        ages = sampler(batch, rng)
        rho_old, rho_new = sc.pair_states(ages)
        out = model(rho_old, rho_new, ages, sc)
        frac = step / max(steps - 1, 1)
        b = beta_start * (beta / beta_start) ** frac
        k = key_bits_smooth(out.p, key_fraction(out.rho), out.pairs_consumed, b)
        if out.discard_weight is not None:
            k_alt = key_bits_smooth(out.alt.p, key_fraction(out.alt.rho), out.alt.pairs_consumed, b)
            k = (1 - out.discard_weight) * k + out.discard_weight * k_alt
        loss = -k.mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 10 == 0 or step == steps - 1:
            history.append({"step": step, "loss": float(loss.detach())})
        if log_every and step % log_every == 0:
            print(f"  krok {step:4d}  koszt {float(loss.detach()):+.5f}  ({time.time() - t0:.1f} s)")
    return history


def train_multistart(
    make_model: Callable[[str, int], torch.nn.Module],
    sc: Scenario,
    sampler: AgeSampler,
    inits: tuple[str, ...] = ("dejmps", "zcheck", "random"),
    seed: int = 0,
    n_eval: int = 512,
    **train_kw,
) -> tuple[torch.nn.Module, list[dict]]:
    """Trenuje model z kilku punktów startowych i zwraca najlepszy wg dokładnego E[K].

    make_model(init, seed) -> model. Wybór najlepszego startu robimy na osobnej
    próbce wieku (inny seed), więc nie jest to dopasowanie do zbioru ewaluacyjnego.
    """
    rng = np.random.default_rng(10_000 + seed)
    val_ages = sampler(n_eval, rng)
    best, best_k, log = None, -1.0, []
    for i, init in enumerate(inits):
        m = make_model(init, seed * 100 + i)
        train(m, sc, sampler, seed=seed * 100 + i, **train_kw)
        k = evaluate(m, sc, val_ages)["K"]
        log.append({"init": init, "K_val": k})
        if k > best_k:
            best, best_k = m, k
    return best, log


def _eval_mode(protocol) -> None:
    if isinstance(protocol, torch.nn.Module):
        protocol.eval()


@torch.no_grad()
def evaluate(
    protocol: DistillationProtocol,
    sc: Scenario,
    ages: torch.Tensor,
    weights: torch.Tensor | None = None,
) -> dict[str, float]:
    """Metryki uśrednione po wieku (ważone, jeśli podano wagi). K liczone dokładnie, bez wygładzania."""
    _eval_mode(protocol)
    rho_old, rho_new = sc.pair_states(ages)
    out = protocol(rho_old, rho_new, ages, sc)
    m = summarize(out.rho, out.p, out.pairs_consumed)
    if weights is None:
        weights = torch.full_like(ages, 1.0 / len(ages))
    return {k: float((v * weights).sum()) for k, v in m.items()}


@torch.no_grad()
def evaluate_pointwise(protocol: DistillationProtocol, sc: Scenario, ages: torch.Tensor) -> dict[str, np.ndarray]:
    """Metryki osobno dla każdego wieku z listy."""
    _eval_mode(protocol)
    rho_old, rho_new = sc.pair_states(ages)
    out = protocol(rho_old, rho_new, ages, sc)
    m = summarize(out.rho, out.p, out.pairs_consumed)
    return {k: v.numpy() for k, v in m.items()}

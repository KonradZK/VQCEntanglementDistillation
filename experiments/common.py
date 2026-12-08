"""Wspólne elementy skryptów eksperymentów: argumenty CLI, ścieżki, zapis wyników."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd  # noqa: E402
import torch  # noqa: E402

RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
RESULTS.mkdir(exist_ok=True)
FIGURES.mkdir(exist_ok=True)
torch.set_num_threads(max(1, torch.get_num_threads()))


def parser(description: str) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--quick", action="store_true", help="mniejsze siatki i mniej kroków (test w kilka minut)")
    p.add_argument("--seeds", type=int, default=None, help="liczba seedów (domyślnie 5, w --quick 2)")
    return p


def n_seeds(args) -> int:
    if args.seeds is not None:
        return args.seeds
    return 2 if args.quick else 5


def save(rows: list[dict], name: str) -> Path:
    path = RESULTS / f"{name}.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    print(f"zapisano {path.relative_to(ROOT)} ({len(rows)} wierszy)")
    return path


class Timer:
    def __enter__(self):
        self.t = time.time()
        return self

    def __exit__(self, *a):
        print(f"czas: {time.time() - self.t:.0f} s")

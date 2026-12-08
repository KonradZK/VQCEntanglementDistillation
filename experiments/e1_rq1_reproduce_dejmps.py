"""E1 / RQ1: czy obwód wariacyjny startujący z LOSOWYCH kątów sam dochodzi do jakości DEJMPS?

Szum Wernera, wiek 0 (obie pary świeże). Dla każdego F0 trenujemy StaticVQC z kilku
losowych startów i porównujemy F, p_succ i K z DEJMPS.
"""

from common import Timer, n_seeds, parser, save

import numpy as np
import torch

from distill import Scenario
from distill.protocols import DEJMPS, StaticVQC
from distill.train import evaluate, fixed_ages, train_multistart


def main():
    args = parser(__doc__).parse_args()
    F_grid = np.linspace(0.8, 0.97, 4 if args.quick else 8)  # tam, gdzie K > 0 i trening ma sygnał
    steps = 150 if args.quick else 300
    rows = []
    with Timer():
        for F in F_grid:
            sc = Scenario(F0=float(F))
            ages = torch.zeros(1)
            ref = evaluate(DEJMPS(1), sc, ages)
            rows.append({"method": "DEJMPS", "F0": F, "seed": -1, **ref})
            for seed in range(n_seeds(args)):
                model, _ = train_multistart(
                    lambda init, s: StaticVQC(init=init, seed=s), sc, fixed_ages(0.0),
                    inits=("random", "random", "random"), seed=seed, steps=steps, lr=0.05, batch=2, n_eval=4,
                )
                m = evaluate(model, sc, ages)
                rows.append({"method": "VQC_random_init", "F0": F, "seed": seed, **m})
            vq = [r["K"] for r in rows if r["F0"] == F and r["method"] != "DEJMPS"]
            print(f"F0={F:.3f}  K DEJMPS={ref['K']:.4f}  K VQC={np.mean(vq):.4f} ± {np.std(vq):.4f}")
    save(rows, "e1_rq1")


if __name__ == "__main__":
    main()

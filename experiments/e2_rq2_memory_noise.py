"""E2 / RQ2: szum pamięci i różny wiek par. Kiedy wyuczony obwód wygrywa z DEJMPS?

Modele wariacyjne trenujemy na wieku z rozkładu jednostajnego na [0, AGE_MAX];
ewaluujemy na gęstej siatce wieku. Porównanie: M0-M3, M3c (próg dobrany na tym samym
rozkładzie), M4 (bez wieku), M5 (hipersieć).
"""

from common import Timer, n_seeds, parser, save

import numpy as np
import torch

from distill import Scenario
from distill.protocols import DEJMPSWithCutoff, HyperVQC, StaticVQC, all_baselines, tune_cutoff
from distill.train import evaluate_pointwise, train_multistart, uniform_ages

AGE_MAX = 1.5


def run(sc: Scenario, label: str, args, rows: list):
    steps_static = 150 if args.quick else 300
    steps_hyper = 250 if args.quick else 500
    grid = torch.linspace(0, AGE_MAX, 9 if args.quick else 31)
    sampler = uniform_ages(0, AGE_MAX)

    def add(method, metrics, seed):
        for i, a in enumerate(grid.tolist()):
            rows.append({"setting": label, "F0": sc.F0, "z_bias": sc.z_bias, "T1_over_T2": sc.T1_over_T2,
                         "method": method, "seed": seed, "age": a, **{k: float(v[i]) for k, v in metrics.items()}})

    for p in all_baselines():
        add(p.name, evaluate_pointwise(p, sc, grid), -1)
    cut = tune_cutoff(sc, torch.linspace(0, AGE_MAX, 301))
    add("M3c_DEJMPS_cutoff", evaluate_pointwise(DEJMPSWithCutoff(cut), sc, grid), -1)
    print(f"[{label}] M3c cutoff = {cut:.3f} T2")

    for seed in range(n_seeds(args)):
        m4, _ = train_multistart(lambda i, s: StaticVQC(init=i, seed=s), sc, sampler,
                                 seed=seed, steps=steps_static, lr=0.03)
        add("M4_VQC_static", evaluate_pointwise(m4, sc, grid), seed)
        m5, log = train_multistart(lambda i, s: HyperVQC(age_scale=AGE_MAX, init=i, seed=s), sc, sampler,
                                   seed=seed, steps=steps_hyper, lr=0.02)
        add("M5_VQC_hypernet", evaluate_pointwise(m5, sc, grid), seed)
        print(f"[{label}] seed {seed}: M5 starts {[(l['init'], round(l['K_val'], 4)) for l in log]}")


def main():
    ap = parser(__doc__)
    ap.add_argument("--only", type=str, default=None, help="setting indices, e.g. 0,1 (saved to a separate file)")
    args = ap.parse_args()
    rows = []
    settings = [
        ("Werner F0=0.85", Scenario(F0=0.85, T1_over_T2=10)),
        ("Werner F0=0.90", Scenario(F0=0.90, T1_over_T2=10)),
        ("Z-bias F0=0.80", Scenario(F0=0.80, z_bias=0.8, T1_over_T2=10)),
        ("AD-dominated F0=0.85", Scenario(F0=0.85, T1_over_T2=0.5)),
    ]
    if args.quick:
        settings = settings[:2]
    suffix = ""
    if args.only:
        idx = [int(i) for i in args.only.split(",")]
        settings = [settings[i] for i in idx]
        suffix = "_part" + "".join(map(str, idx))
    with Timer():
        for label, sc in settings:
            run(sc, label, args, rows)
    save(rows, "e2_rq2" + suffix)


if __name__ == "__main__":
    main()

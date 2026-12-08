# Age-aware variational entanglement distillation

A course project for Quantum Machine Learning (Adam Mickiewicz University). We test whether
a variational 2 → 1 distillation circuit that knows the age of both Bell pairs yields more
secret key than BBPSSW, DEJMPS and a circuit trained without that information, when the
pairs decay in quantum memory. Everything is exact classical simulation.

## Quick start

```bash
pip install -r requirements.txt        # torch, numpy, pandas, matplotlib, pytest, pennylane
python -m pytest                       # 19 tests, about 5 s
cd experiments
python e0_sanity.py                    # simulator vs analytic formulas
python e1_rq1_reproduce_dejmps.py --quick   # every script has a --quick mode (a few minutes)
python summarize.py                    # results/*.csv -> results/summary.md
python plots.py                        # results/*.csv -> figures/*.png
python deck_charts.py                  # presentation-style charts -> figures/deck_*.png
```

Full runs take about 40 minutes in total on 2 CPU cores. All scripts accept
`--seeds N` (shipped results: E1 and E4 with 5 seeds, E2 with 3).
E2 can be split into parts: `--only 0,1` and `--only 2,3` (then concatenate the CSV files).

## Layout

```text
src/distill/
├── linalg.py            batched density matrices, gates, partial trace, Rot as in PennyLane
├── noise.py             Bell states, post-generation state (Werner / z_bias), T1/T2 memory, gate noise
├── scenario.py          link parameters, pair age ~ Geom(p_gen) * tau, exact age distribution
├── simulate.py          one 2 -> 1 round: rotations, local CNOTs, measurement, postselection (LOCC guard)
├── metrics.py           F, F_best, Q_X, Q_Z, r = 1 - h(Q_X) - h(Q_Z), K = p * max(r,0) / pairs
├── train.py             training (Adam, beta annealing), multistart, exact evaluation
└── protocols/
    ├── baselines.py     M0 no distillation, M1 BBPSSW, M2/M3 DEJMPS, M3c DEJMPS with an age cutoff
    └── vqc.py           M4 StaticVQC, M5 HyperVQC (hypernetwork + learned cutoff), BinnedVQC
experiments/             e0 ... e4, summarize.py, plots.py, deck_charts.py, common.py
tests/                   test_core.py, test_pennylane_crosscheck.py
results/, figures/       CSV results and figures
```

## Key design decisions

- **Exact simulation instead of shots.** Everything is computed on 16×16 density matrices
  (torch, complex128). Gradients are exact, results are reproducible, and evaluation over
  the age distribution is an exact sum, not sampling.
- **Own simulator, independently checked.** `test_pennylane_crosscheck.py` compares the
  pre-measurement state with PennyLane `default.mixed` (agreement 1e-10). The tests also
  compare BBPSSW and DEJMPS with their analytic formulas (agreement 1e-15).
- **LOCC enforced in code.** `local_cnot` refuses any gate between nodes.
- **Metric: secret-key bits per generated pair (K).** It penalises both low fidelity and
  rare success. Fidelity is measured to the closest Bell state, since a local Pauli
  correction costs nothing.
- **Fair comparison with a discard decision.** A local circuit cannot "switch off" the CNOT,
  so it cannot cleanly discard the old pair. M5 therefore has, like the hand-made M3c policy,
  an explicit discard option: a learned age cutoff `sigmoid(s (x − c))`. An earlier version
  with a free network output fell into an "always discard" minimum.
- **Training.** Cost `−E[p · softplus_β(r) / 2]`; β grows from 3 to 30, because with a sharp β
  the gradient vanishes wherever the key is zero. Multistart from DEJMPS, "Z-check"
  (no rotations) and a random point. The best start is chosen on a separate age sample.

## Experiments

| Script | Question | What it does |
| --- | --- | --- |
| `e0_sanity.py` | check | simulator vs BBPSSW/DEJMPS formulas |
| `e1_rq1_reproduce_dejmps.py` | RQ1 | VQC from random angles vs DEJMPS (Werner, age 0) |
| `e2_rq2_memory_noise.py` | RQ2 | K as a function of age; 4 noise regimes |
| `e3_rq3_value_of_age.py` | RQ3 | E[K] as a function of p_gen (age ~ Geom) |
| `e4_rq4_regime_map.py` | RQ4 | T2/τ × p_gen map: who wins |

## Results

Full numbers: `results/summary.md`.

- **RQ1 (E1).** A circuit trained from random angles recovers DEJMPS: across 8 points
  F0 ∈ [0.80, 0.97] and 5 seeds the difference in fidelity, p_succ and K is < 10⁻⁶.
- **RQ2 (E2).** Under Pauli noise (Werner, Z-biased) M5 coincides with M3c: the learned
  circuit is DEJMPS and all of the age dependence is the discard cutoff. With memory
  dominated by amplitude damping (T1 = 0.5 T2) the old pair is no longer Bell-diagonal and
  M5 finds better rotations: K = 0.120 / 0.081 / 0.049 vs 0.105 / 0.064 / 0.034 for DEJMPS at
  ages 0.05 / 0.10 / 0.15 T2 (+14% / +28% / +45%).
- **RQ3 (E3).** Knowing the age matters when generation is rare: M5 gives +61% key over M4
  at p_gen = 0.01, +22% at 0.02, +3% at 0.05 and 0% at 0.1; the gain comes from the discard
  cutoff (M5 ≈ M3c). Where it helps most, not waiting at all (M0) is still better.
  The E3 run stopped after 4 of 6 p_gen values: the numbers are in
  `results/e3_rq3_partial_log.txt` (`deck_charts.py` plots them); a full CSV needs a rerun.
- **RQ4 (E4).** At F0 = 0.90 no distillation (M0) wins in all 20 cells of the T2/τ × p_gen
  grid: a fresh pair already gives 0.29 bits, and distillation divides the result by two pairs.
  At F0 = 0.85 (a fresh pair gives only 0.06 bits) distillation wins in 14 of 20 cells,
  with up to 2.7× more key; it loses with poor memory and rare generation.

## Limitations

- The ansatz has one CNOT layer and a fixed acceptance rule (matching outcomes). Quick checks
  with a deeper ansatz and a learned acceptance rule gave no gain.
- A single 2 → 1 round; no multi-round distillation and no scheduling of multiple memories.
- The key is computed asymptotically (BBM92), without finite-size effects.

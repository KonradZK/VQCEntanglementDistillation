# Summary of results

## RQ1: does training from random angles recover DEJMPS?

Yes. In 8 points F0 ∈ [0.80, 0.97] the maximum difference from DEJMPS is: K 3.2e-07, F (to the closest Bell state) 2.6e-07, p_succ 2.7e-09.

## RQ2: does the learned circuit beat DEJMPS under memory noise?

Mean K over age Δt/T2 ∈ [0, 1.5] (M4, M5: mean over seeds):

| Regime | M0 | M3 DEJMPS | M3c DEJMPS + cutoff | M4 VQC | M5 VQC + age | M5 − M3c (max pointwise) |
| --- | --- | --- | --- | --- | --- | --- |
| Werner F0=0.85 | 0.0620 | 0.0260 | 0.0473 | 0.0263 | 0.0472 | +0.0000 |
| Werner F0=0.90 | 0.2933 | 0.0650 | 0.1559 | 0.1287 | 0.1551 | +0.0000 |
| Z-bias F0=0.80 | 0.0776 | 0.0222 | 0.0505 | 0.0349 | 0.0505 | +0.0000 |
| AD-dominated F0=0.85 | 0.0620 | 0.0123 | 0.0389 | 0.0259 | 0.0403 | +0.0177 |

_rq3: no data (results/e3_rq3.csv)_

## RQ4 (F0 = 0.85): when does distillation pay off?

No distillation (M0) wins in 6 of 20 cells of the T2/τ × p_gen grid.

| T2/τ \ p_gen | 0.01 | 0.03 | 0.1 | 0.3 |
| --- | --- | --- | --- | --- |
| 10 | M0 0.062 | M0 0.062 | M0 0.062 | M3c 0.070 |
| 30 | M0 0.062 | M0 0.062 | M3c 0.076 | M3c 0.117 |
| 100 | M0 0.062 | M3c 0.078 | M3c 0.122 | M3 0.149 |
| 300 | M3c 0.078 | M3c 0.119 | M3 0.149 | M3 0.160 |
| 1000 | M5 0.123 | M3 0.149 | M3 0.161 | M3 0.165 |

## RQ4 (F0 = 0.9): when does distillation pay off?

No distillation (M0) wins in 20 of 20 cells of the T2/τ × p_gen grid.

| T2/τ \ p_gen | 0.01 | 0.03 | 0.1 | 0.3 |
| --- | --- | --- | --- | --- |
| 10 | M0 0.293 | M0 0.293 | M0 0.293 | M0 0.293 |
| 30 | M0 0.293 | M0 0.293 | M0 0.293 | M0 0.293 |
| 100 | M0 0.293 | M0 0.293 | M0 0.293 | M0 0.293 |
| 300 | M0 0.293 | M0 0.293 | M0 0.293 | M0 0.293 |
| 1000 | M0 0.293 | M0 0.293 | M0 0.293 | M0 0.293 |

# M5 — zero-shot MACE voltage (MACE-MP-0 medium, single-point)

mu_Li = -1.9068 eV/atom. Computed for 2665 / 2665 electrodes.

| Subset | n | MAE (V) | mean signed error (V) | RMSE (V) |
|---|---|---|---|---|
| All | 2665 | 0.198 | -0.014 | 0.326 |
| Without Mn/Ni/Co | 1540 | 0.212 | -0.002 | 0.345 |
| With Mn/Ni/Co | 1125 | 0.178 | -0.031 | 0.298 |
| Contains Mn | 647 | 0.155 | -0.021 | 0.288 |
| Contains Ni | 255 | 0.177 | -0.010 | 0.278 |
| Contains Co | 355 | 0.223 | -0.062 | 0.348 |

Mean signed error > 0 means MACE over-predicts the DFT voltage.
Caveat: MACE-MP-0 was trained on MPtrj; these structures are likely in its training data.


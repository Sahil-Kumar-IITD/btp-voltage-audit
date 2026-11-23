# Phase 9.1 — gravimetric capacity under the same audit protocols

Target: MP `capacity_grav` (mAh/g); same 15 frozen splits as voltage. Test metrics, mean ± s.d. over seeds.

Left out (incomplete): C_M1b_magpie_xgb_pair (5/15 splits).

## Is capacity a learning problem? Formula arithmetic vs MP

Q = F·Δx / M(lithiated formula unit), computed from the charged and discharged formulas alone, for 2665/2665 electrodes: MAE **0.000 mAh/g**, median 0.000, max 0.00; 100.0% within 1 mAh/g. Capacity spread in the data: mean 134, s.d. 81 mAh/g.

## Test MAE (mAh/g)

| Model | Input | Random | Composition-aware | OOD (Mn/Ni/Co) |
|---|---|---|---|---|
| C_analytic | formula arithmetic, no learning | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 |
| C_M0_mean | train mean | 58.8 ± 2.1 | 59.5 ± 4.4 | 53.7 ± 0.1 |
| C_M1_magpie_xgb | discharged formula only | 29.2 ± 1.7 | 33.8 ± 5.2 | 40.8 ± 1.1 |
| C_M2b_cgcnn_phys | discharged structure only | 28.1 ± 1.0 | 31.6 ± 6.2 | 39.9 ± 1.0 |
| C_M3b_siamese_phys | both structures | 2.2 ± 0.6 | 2.7 ± 0.8 | 2.4 ± 0.4 |

## R² on test

| Model | Random | Composition-aware | OOD (Mn/Ni/Co) |
|---|---|---|---|
| C_analytic | 1.000 | 1.000 | 1.000 |
| C_M0_mean | -0.003 | -0.032 | -0.051 |
| C_M1_magpie_xgb | 0.547 | 0.485 | 0.203 |
| C_M2b_cgcnn_phys | 0.587 | 0.533 | 0.203 |
| C_M3b_siamese_phys | 0.982 | 0.961 | 0.997 |

## Skill vs M0 (1 − MAE/MAE_M0): capacity | voltage

| Model | Random | Composition-aware | OOD (Mn/Ni/Co) |
|---|---|---|---|
| C_analytic | 100% \| — | 100% \| — | 100% \| — |
| C_M1_magpie_xgb | 50% \| 50% | 43% \| 42% | 24% \| 41% |
| C_M2b_cgcnn_phys | 52% \| 54% | 47% \| 48% | 26% \| 4% |
| C_M3b_siamese_phys | 96% \| 59% | 95% \| 54% | 95% \| 17% |

## Degradation OOD / random (MAE ratio)

- C_M0_mean: 0.91×
- C_M1_magpie_xgb: 1.40×
- C_M2b_cgcnn_phys: 1.42×
- C_M3b_siamese_phys: 1.11×

## Paired t-tests (identical splits; ΔMAE = first − second)

| Comparison | Random | Composition-aware | OOD (Mn/Ni/Co) |
|---|---|---|---|
| C_M3b_siamese_phys vs C_M2b_cgcnn_phys | -25.9, p = 4e-07, 5/5 | -28.9, p = 0.00063, 5/5 | -37.5, p = 2.4e-07, 5/5 |
| C_M2b_cgcnn_phys vs C_M1_magpie_xgb | -1.1, p = 0.38, 3/5 | -2.2, p = 0.02, 5/5 | -0.9, p = 0.18, 4/5 |

## OOD MAE by withheld element (mAh/g)

| Element | C_analytic | C_M0_mean | C_M1_magpie_xgb | C_M2b_cgcnn_phys | C_M3b_siamese_phys |
|---|---|---|---|---|---|
| Mn | 0.0 | 53.5 | 41.5 | 41.7 | 2.2 |
| Ni | 0.0 | 51.3 | 34.1 | 35.0 | 2.2 |
| Co | 0.0 | 55.3 | 45.6 | 41.4 | 3.1 |

![skill](figures/capacity_skill.png)

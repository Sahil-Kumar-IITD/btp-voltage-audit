# Model comparison — M0 to M3b

M2 = CGCNN (discharged structure); M3 = Siamese CGCNN (both structures); b = physical (Magpie) atom features instead of a learned embedding. All models use identical frozen splits; mean ± s.d. over seeds.

## 1. Test MAE (V)

| Model | Random | Composition-aware | OOD (Mn/Ni/Co) |
|---|---|---|---|
| M0_mean | 0.892 ± 0.039 | 0.871 ± 0.044 | 0.837 ± 0.005 |
| M1_magpie_xgb | 0.449 ± 0.028 | 0.506 ± 0.049 | 0.491 ± 0.013 |
| M2_cgcnn | 0.419 ± 0.029 | 0.477 ± 0.056 | 0.843 ± 0.214 |
| M2b_cgcnn_phys | 0.411 ± 0.020 | 0.455 ± 0.043 | 0.799 ± 0.029 |
| M3_siamese_cgcnn | 0.382 ± 0.028 | 0.419 ± 0.051 | 0.850 ± 0.188 |
| M3b_siamese_phys | 0.362 ± 0.026 | 0.401 ± 0.039 | 0.691 ± 0.046 |
| M5_mace_zeroshot | 0.212 ± 0.015 | 0.197 ± 0.024 | 0.178 ± 0.000 |
| M4_mace_head | 0.244 ± 0.014 | 0.276 ± 0.035 | 0.327 ± 0.011 |
| M4d_mace_delta | 0.168 ± 0.012 | 0.179 ± 0.026 | 0.174 ± 0.008 |
| M3b_siamese_phys_ens5 | 0.342 ± 0.022 | — | 0.696 ± 0.018 |
| M4d_mace_delta_ens5 | 0.160 ± 0.013 | 0.173 ± 0.028 | 0.170 ± 0.005 |

## 2. Skill relative to M0 (1 − MAE/MAE_M0)

| Model | Random | Composition-aware | OOD (Mn/Ni/Co) |
|---|---|---|---|
| M1_magpie_xgb | 50% | 42% | 41% |
| M2_cgcnn | 53% | 45% | -1% |
| M2b_cgcnn_phys | 54% | 48% | 4% |
| M3_siamese_cgcnn | 57% | 52% | -2% |
| M3b_siamese_phys | 59% | 54% | 17% |
| M5_mace_zeroshot | 76% | 77% | 79% |
| M4_mace_head | 73% | 68% | 61% |
| M4d_mace_delta | 81% | 80% | 79% |
| M3b_siamese_phys_ens5 | 62% | — | 17% |
| M4d_mace_delta_ens5 | 82% | 80% | 80% |

## 3. Paired t-tests on identical splits (two-sided)

ΔMAE = MAE(model) − MAE(reference); negative means the model is better. Wins = seeds where the model is lower.

| Model | Reference | Protocol | n | ΔMAE (V) | t | p | Wins |
|---|---|---|---|---|---|---|---|
| M3_siamese_cgcnn | M2_cgcnn | Random | 5 | -0.037 | -2.93 | 0.0429 | 5/5 |
| M3_siamese_cgcnn | M2_cgcnn | Composition-aware | 5 | -0.058 | -3.83 | 0.0186 | 5/5 |
| M3_siamese_cgcnn | M2_cgcnn | OOD (Mn/Ni/Co) | 5 | +0.007 | 0.10 | 0.926 | 3/5 |
| M3_siamese_cgcnn | M1_magpie_xgb | Random | 5 | -0.067 | -4.07 | 0.0152 | 5/5 |
| M3_siamese_cgcnn | M1_magpie_xgb | Composition-aware | 5 | -0.087 | -5.46 | 0.00546 | 5/5 |
| M3_siamese_cgcnn | M1_magpie_xgb | OOD (Mn/Ni/Co) | 5 | +0.359 | 4.37 | 0.0119 | 0/5 |
| M2b_cgcnn_phys | M2_cgcnn | Random | 5 | -0.008 | -0.92 | 0.412 | 3/5 |
| M2b_cgcnn_phys | M2_cgcnn | Composition-aware | 5 | -0.022 | -1.25 | 0.28 | 3/5 |
| M2b_cgcnn_phys | M2_cgcnn | OOD (Mn/Ni/Co) | 5 | -0.044 | -0.48 | 0.655 | 3/5 |
| M2b_cgcnn_phys | M1_magpie_xgb | Random | 5 | -0.038 | -4.14 | 0.0143 | 5/5 |
| M2b_cgcnn_phys | M1_magpie_xgb | Composition-aware | 5 | -0.051 | -5.48 | 0.0054 | 5/5 |
| M2b_cgcnn_phys | M1_magpie_xgb | OOD (Mn/Ni/Co) | 5 | +0.309 | 18.78 | 4.74e-05 | 0/5 |
| M3b_siamese_phys | M3_siamese_cgcnn | Random | 5 | -0.020 | -2.41 | 0.0734 | 5/5 |
| M3b_siamese_phys | M3_siamese_cgcnn | Composition-aware | 5 | -0.018 | -1.31 | 0.259 | 3/5 |
| M3b_siamese_phys | M3_siamese_cgcnn | OOD (Mn/Ni/Co) | 5 | -0.159 | -1.69 | 0.166 | 4/5 |
| M3b_siamese_phys | M2b_cgcnn_phys | Random | 5 | -0.049 | -4.61 | 0.00996 | 5/5 |
| M3b_siamese_phys | M2b_cgcnn_phys | Composition-aware | 5 | -0.054 | -6.12 | 0.00362 | 5/5 |
| M3b_siamese_phys | M2b_cgcnn_phys | OOD (Mn/Ni/Co) | 5 | -0.109 | -3.32 | 0.0295 | 4/5 |
| M3b_siamese_phys | M1_magpie_xgb | Random | 5 | -0.087 | -6.51 | 0.00287 | 5/5 |
| M3b_siamese_phys | M1_magpie_xgb | Composition-aware | 5 | -0.105 | -7.07 | 0.00211 | 5/5 |
| M3b_siamese_phys | M1_magpie_xgb | OOD (Mn/Ni/Co) | 5 | +0.200 | 10.38 | 0.000486 | 0/5 |
| M5_mace_zeroshot | M1_magpie_xgb | Random | 5 | -0.237 | -25.07 | 1.5e-05 | 5/5 |
| M5_mace_zeroshot | M1_magpie_xgb | Composition-aware | 5 | -0.309 | -18.10 | 5.48e-05 | 5/5 |
| M5_mace_zeroshot | M1_magpie_xgb | OOD (Mn/Ni/Co) | 5 | -0.313 | -53.32 | 7.4e-07 | 5/5 |
| M5_mace_zeroshot | M3b_siamese_phys | Random | 5 | -0.150 | -18.43 | 5.1e-05 | 5/5 |
| M5_mace_zeroshot | M3b_siamese_phys | Composition-aware | 5 | -0.204 | -28.47 | 9.06e-06 | 5/5 |
| M5_mace_zeroshot | M3b_siamese_phys | OOD (Mn/Ni/Co) | 5 | -0.513 | -24.71 | 1.59e-05 | 5/5 |
| M4_mace_head | M3b_siamese_phys | Random | 5 | -0.118 | -12.81 | 0.000214 | 5/5 |
| M4_mace_head | M3b_siamese_phys | Composition-aware | 5 | -0.125 | -10.09 | 0.000544 | 5/5 |
| M4_mace_head | M3b_siamese_phys | OOD (Mn/Ni/Co) | 5 | -0.363 | -14.34 | 0.000138 | 5/5 |
| M4_mace_head | M1_magpie_xgb | Random | 5 | -0.204 | -23.70 | 1.88e-05 | 5/5 |
| M4_mace_head | M1_magpie_xgb | Composition-aware | 5 | -0.230 | -11.33 | 0.000346 | 5/5 |
| M4_mace_head | M1_magpie_xgb | OOD (Mn/Ni/Co) | 5 | -0.163 | -17.02 | 6.98e-05 | 5/5 |
| M4d_mace_delta | M5_mace_zeroshot | Random | 5 | -0.045 | -12.57 | 0.00023 | 5/5 |
| M4d_mace_delta | M5_mace_zeroshot | Composition-aware | 5 | -0.019 | -6.32 | 0.0032 | 5/5 |
| M4d_mace_delta | M5_mace_zeroshot | OOD (Mn/Ni/Co) | 5 | -0.004 | -1.19 | 0.3 | 4/5 |
| M4d_mace_delta | M4_mace_head | Random | 5 | -0.077 | -14.68 | 0.000125 | 5/5 |
| M4d_mace_delta | M4_mace_head | Composition-aware | 5 | -0.097 | -6.33 | 0.00319 | 5/5 |
| M4d_mace_delta | M4_mace_head | OOD (Mn/Ni/Co) | 5 | -0.154 | -32.17 | 5.57e-06 | 5/5 |
| M4d_mace_delta | M3b_siamese_phys | Random | 5 | -0.194 | -27.27 | 1.08e-05 | 5/5 |
| M4d_mace_delta | M3b_siamese_phys | Composition-aware | 5 | -0.223 | -24.84 | 1.56e-05 | 5/5 |
| M4d_mace_delta | M3b_siamese_phys | OOD (Mn/Ni/Co) | 5 | -0.517 | -22.43 | 2.34e-05 | 5/5 |
| M4d_mace_delta | M1_magpie_xgb | Random | 5 | -0.281 | -22.89 | 2.16e-05 | 5/5 |
| M4d_mace_delta | M1_magpie_xgb | Composition-aware | 5 | -0.328 | -17.24 | 6.64e-05 | 5/5 |
| M4d_mace_delta | M1_magpie_xgb | OOD (Mn/Ni/Co) | 5 | -0.317 | -61.15 | 4.28e-07 | 5/5 |
| M3b_siamese_phys_ens5 | M3b_siamese_phys | Random | 5 | -0.020 | -3.54 | 0.0241 | 5/5 |
| M3b_siamese_phys_ens5 | M3b_siamese_phys | OOD (Mn/Ni/Co) | 5 | +0.005 | 0.30 | 0.78 | 2/5 |
| M4d_mace_delta_ens5 | M4d_mace_delta | Random | 5 | -0.007 | -4.32 | 0.0125 | 5/5 |
| M4d_mace_delta_ens5 | M4d_mace_delta | Composition-aware | 5 | -0.005 | -1.64 | 0.176 | 4/5 |
| M4d_mace_delta_ens5 | M4d_mace_delta | OOD (Mn/Ni/Co) | 5 | -0.004 | -1.91 | 0.129 | 3/5 |

## 4. OOD test MAE by withheld element (V)

| Element | Electrodes | M0_mean | M1_magpie_xgb | M2_cgcnn | M2b_cgcnn_phys | M3_siamese_cgcnn | M3b_siamese_phys | M5_mace_zeroshot | M4_mace_head | M4d_mace_delta | M3b_siamese_phys_ens5 | M4d_mace_delta_ens5 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Mn | 647 | 0.707 ± 0.004 | 0.482 ± 0.015 | 0.911 ± 0.287 | 0.878 ± 0.056 | 0.901 ± 0.213 | 0.774 ± 0.065 | 0.155 ± 0.000 | 0.340 ± 0.014 | 0.154 ± 0.012 | 0.779 ± 0.024 | 0.148 ± 0.008 |
| Ni | 255 | 1.032 ± 0.006 | 0.544 ± 0.027 | 0.798 ± 0.138 | 0.892 ± 0.032 | 0.890 ± 0.248 | 0.694 ± 0.077 | 0.177 ± 0.000 | 0.320 ± 0.022 | 0.178 ± 0.008 | 0.701 ± 0.028 | 0.179 ± 0.002 |
| Co | 355 | 0.850 ± 0.006 | 0.448 ± 0.024 | 0.770 ± 0.254 | 0.574 ± 0.034 | 0.730 ± 0.189 | 0.489 ± 0.019 | 0.223 ± 0.000 | 0.308 ± 0.007 | 0.217 ± 0.005 | 0.487 ± 0.008 | 0.213 ± 0.005 |

Skill vs M0 per element:

| Element | M1_magpie_xgb | M2_cgcnn | M2b_cgcnn_phys | M3_siamese_cgcnn | M3b_siamese_phys | M5_mace_zeroshot | M4_mace_head | M4d_mace_delta | M3b_siamese_phys_ens5 | M4d_mace_delta_ens5 |
|---|---|---|---|---|---|---|---|---|---|---|
| Mn | +32% | -29% | -24% | -27% | -9% | +78% | +52% | +78% | -10% | +79% |
| Ni | +47% | +23% | +14% | +14% | +33% | +83% | +69% | +83% | +32% | +83% |
| Co | +47% | +9% | +32% | +14% | +42% | +74% | +64% | +75% | +43% | +75% |

## 5. RQ4 — does encoding both structures help? (M3 vs M2)

- **Random:** M3_siamese_cgcnn improves on M2_cgcnn by 0.037 V (paired t = -2.93, p = 0.0429, 5/5 seeds).
- **Composition-aware:** M3_siamese_cgcnn improves on M2_cgcnn by 0.058 V (paired t = -3.83, p = 0.0186, 5/5 seeds).
- **OOD (Mn/Ni/Co):** no significant difference from M2_cgcnn (ΔMAE +0.007 V, p = 0.93, 3/5 seeds).

## 6. RQ3 mechanism — do physical atom features fix OOD? (M2b vs M2)

- **Random:** no significant difference from M2_cgcnn (ΔMAE -0.008 V, p = 0.41, 3/5 seeds).
- **Composition-aware:** no significant difference from M2_cgcnn (ΔMAE -0.022 V, p = 0.28, 3/5 seeds).
- **OOD (Mn/Ni/Co):** no significant difference from M2_cgcnn (ΔMAE -0.044 V, p = 0.65, 3/5 seeds).

## 7. Both fixes together (M3b vs M3)

- **Random:** no significant difference from M3_siamese_cgcnn (ΔMAE -0.020 V, p = 0.07, 5/5 seeds).
- **Composition-aware:** no significant difference from M3_siamese_cgcnn (ΔMAE -0.018 V, p = 0.26, 3/5 seeds).
- **OOD (Mn/Ni/Co):** no significant difference from M3_siamese_cgcnn (ΔMAE -0.159 V, p = 0.17, 4/5 seeds).

## 8. Does pairing help once atoms have physical features? (M3b vs M2b)

- **Random:** M3b_siamese_phys improves on M2b_cgcnn_phys by 0.049 V (paired t = -4.61, p = 0.00996, 5/5 seeds).
- **Composition-aware:** M3b_siamese_phys improves on M2b_cgcnn_phys by 0.054 V (paired t = -6.12, p = 0.00362, 5/5 seeds).
- **OOD (Mn/Ni/Co):** M3b_siamese_phys improves on M2b_cgcnn_phys by 0.109 V (paired t = -3.32, p = 0.0295, 4/5 seeds).

## 9. RQ5 — frozen MACE features vs best GNN (M4 vs M3b)

- **Random:** M4_mace_head improves on M3b_siamese_phys by 0.118 V (paired t = -12.81, p = 0.000214, 5/5 seeds).
- **Composition-aware:** M4_mace_head improves on M3b_siamese_phys by 0.125 V (paired t = -10.09, p = 0.000544, 5/5 seeds).
- **OOD (Mn/Ni/Co):** M4_mace_head improves on M3b_siamese_phys by 0.363 V (paired t = -14.34, p = 0.000138, 5/5 seeds).

## 10. RQ5 — does a learned correction improve zero-shot MACE? (M4d vs M5)

- **Random:** M4d_mace_delta improves on M5_mace_zeroshot by 0.045 V (paired t = -12.57, p = 0.00023, 5/5 seeds).
- **Composition-aware:** M4d_mace_delta improves on M5_mace_zeroshot by 0.019 V (paired t = -6.32, p = 0.0032, 5/5 seeds).
- **OOD (Mn/Ni/Co):** no significant difference from M5_mace_zeroshot (ΔMAE -0.004 V, p = 0.30, 4/5 seeds).

## 11. RQ5 — best MACE model vs composition baseline (M4d vs M1)

- **Random:** M4d_mace_delta improves on M1_magpie_xgb by 0.281 V (paired t = -22.89, p = 2.16e-05, 5/5 seeds).
- **Composition-aware:** M4d_mace_delta improves on M1_magpie_xgb by 0.328 V (paired t = -17.24, p = 6.64e-05, 5/5 seeds).
- **OOD (Mn/Ni/Co):** M4d_mace_delta improves on M1_magpie_xgb by 0.317 V (paired t = -61.15, p = 4.28e-07, 5/5 seeds).

_Caveat: MACE-MP-0 was pretrained on MPtrj (Materials Project), which very likely contains these structures, including the Mn/Ni/Co ones — M4/M5 OOD numbers are not a clean out-of-distribution test._

_With n = 5 seeds a paired t-test has low power; report ΔMAE and wins alongside p._


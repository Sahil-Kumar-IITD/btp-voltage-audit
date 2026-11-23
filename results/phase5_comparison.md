# Phase 5 — paired-structure model (RQ4)

M3 = Siamese CGCNN, one shared encoder on the charged AND discharged structure. All models use identical frozen splits; mean ± s.d. over seeds.

## 1. Test MAE (V)

| Model | Random | Composition-aware | OOD (Mn/Ni/Co) |
|---|---|---|---|
| M0_mean | 0.892 ± 0.039 | 0.871 ± 0.044 | 0.837 ± 0.005 |
| M1_magpie_xgb | 0.449 ± 0.028 | 0.506 ± 0.049 | 0.491 ± 0.013 |
| M2_cgcnn | 0.419 ± 0.029 | 0.477 ± 0.056 | 0.843 ± 0.214 |
| M3_siamese_cgcnn | 0.382 ± 0.028 | 0.419 ± 0.051 | 0.850 ± 0.188 |

## 2. Skill relative to M0 (1 − MAE/MAE_M0)

| Model | Random | Composition-aware | OOD (Mn/Ni/Co) |
|---|---|---|---|
| M1_magpie_xgb | 50% | 42% | 41% |
| M2_cgcnn | 53% | 45% | -1% |
| M3_siamese_cgcnn | 57% | 52% | -2% |

## 3. Paired t-tests on identical splits (two-sided)

ΔMAE = MAE(M3) − MAE(other); negative means M3 is better. Wins = seeds where M3 is lower.

| Comparison | Protocol | n | ΔMAE (V) | t | p | M3 wins |
|---|---|---|---|---|---|---|
| M3 vs M2_cgcnn | Random | 5 | -0.037 | -2.93 | 0.0429 | 5/5 |
| M3 vs M2_cgcnn | Composition-aware | 5 | -0.058 | -3.83 | 0.0186 | 5/5 |
| M3 vs M2_cgcnn | OOD (Mn/Ni/Co) | 5 | +0.007 | 0.10 | 0.926 | 3/5 |
| M3 vs M1_magpie_xgb | Random | 5 | -0.067 | -4.07 | 0.0152 | 5/5 |
| M3 vs M1_magpie_xgb | Composition-aware | 5 | -0.087 | -5.46 | 0.00546 | 5/5 |
| M3 vs M1_magpie_xgb | OOD (Mn/Ni/Co) | 5 | +0.359 | 4.37 | 0.0119 | 0/5 |

## 4. OOD test MAE by withheld element (V)

| Element | Electrodes | M0_mean | M1_magpie_xgb | M2_cgcnn | M3_siamese_cgcnn |
|---|---|---|---|---|---|
| Mn | 647 | 0.707 ± 0.004 | 0.482 ± 0.015 | 0.911 ± 0.287 | 0.901 ± 0.213 |
| Ni | 255 | 1.032 ± 0.006 | 0.544 ± 0.027 | 0.798 ± 0.138 | 0.890 ± 0.248 |
| Co | 355 | 0.850 ± 0.006 | 0.448 ± 0.024 | 0.770 ± 0.254 | 0.730 ± 0.189 |

Skill vs M0 per element:

| Element | M1_magpie_xgb | M2_cgcnn | M3_siamese_cgcnn |
|---|---|---|---|
| Mn | +32% | -29% | -27% |
| Ni | +47% | +23% | +14% |
| Co | +47% | +9% | +14% |

## 5. RQ4 — does encoding both structures help?

- **Random:** M3 improves on M2 by 0.037 V (paired t = -2.93, p = 0.0429, 5/5 seeds).
- **Composition-aware:** M3 improves on M2 by 0.058 V (paired t = -3.83, p = 0.0186, 5/5 seeds).
- **OOD (Mn/Ni/Co):** no significant difference from M2 (ΔMAE +0.007 V, p = 0.93, 3/5 seeds).

_With n = 5 seeds a paired t-test has low power; report ΔMAE and wins alongside p._


# Results summary

Test MAE in volts vs Materials Project GGA+U average voltage; mean ± std over seeds.

## MAE (V)

| Model | random | composition | ood_mnnico |
|---|---|---|---|
| M0_mean | 0.892 ± 0.039 (n=5) | 0.871 ± 0.044 (n=5) | 0.837 ± 0.005 (n=5) |
| M1_magpie_xgb | 0.449 ± 0.028 (n=5) | 0.506 ± 0.049 (n=5) | 0.491 ± 0.013 (n=5) |
| M2_cgcnn | 0.419 ± 0.029 (n=5) | 0.477 ± 0.056 (n=5) | 0.843 ± 0.214 (n=5) |
| M2b_cgcnn_phys | 0.411 ± 0.020 (n=5) | 0.455 ± 0.043 (n=5) | 0.799 ± 0.029 (n=5) |
| M3_siamese_cgcnn | 0.382 ± 0.028 (n=5) | 0.419 ± 0.051 (n=5) | 0.850 ± 0.188 (n=5) |
| M3b_siamese_phys | 0.362 ± 0.026 (n=5) | 0.401 ± 0.039 (n=5) | 0.691 ± 0.046 (n=5) |
| M3b_siamese_phys_ens5 | 0.342 ± 0.022 (n=5) | — | 0.696 ± 0.018 (n=5) |
| M4_mace_head | 0.244 ± 0.014 (n=5) | 0.276 ± 0.035 (n=5) | 0.327 ± 0.011 (n=5) |
| M4d_mace_delta | 0.168 ± 0.012 (n=5) | 0.179 ± 0.026 (n=5) | 0.174 ± 0.008 (n=5) |
| M4d_mace_delta_ens5 | 0.160 ± 0.013 (n=5) | 0.173 ± 0.028 (n=5) | 0.170 ± 0.005 (n=5) |
| M5_mace_zeroshot | 0.212 ± 0.015 (n=5) | 0.197 ± 0.024 (n=5) | 0.178 ± 0.000 (n=5) |

## RMSE (V)

| Model | random | composition | ood_mnnico |
|---|---|---|---|
| M0_mean | 1.134 ± 0.041 (n=5) | 1.119 ± 0.061 (n=5) | 1.040 ± 0.004 (n=5) |
| M1_magpie_xgb | 0.671 ± 0.057 (n=5) | 0.705 ± 0.056 (n=5) | 0.639 ± 0.013 (n=5) |
| M2_cgcnn | 0.628 ± 0.055 (n=5) | 0.705 ± 0.080 (n=5) | 1.078 ± 0.242 (n=5) |
| M2b_cgcnn_phys | 0.613 ± 0.053 (n=5) | 0.684 ± 0.088 (n=5) | 0.973 ± 0.029 (n=5) |
| M3_siamese_cgcnn | 0.580 ± 0.038 (n=5) | 0.646 ± 0.088 (n=5) | 1.061 ± 0.226 (n=5) |
| M3b_siamese_phys | 0.567 ± 0.051 (n=5) | 0.592 ± 0.072 (n=5) | 0.859 ± 0.053 (n=5) |
| M3b_siamese_phys_ens5 | 0.537 ± 0.052 (n=5) | — | 0.862 ± 0.018 (n=5) |
| M4_mace_head | 0.392 ± 0.050 (n=5) | 0.456 ± 0.069 (n=5) | 0.462 ± 0.017 (n=5) |
| M4d_mace_delta | 0.302 ± 0.050 (n=5) | 0.296 ± 0.057 (n=5) | 0.289 ± 0.009 (n=5) |
| M4d_mace_delta_ens5 | 0.294 ± 0.052 (n=5) | 0.296 ± 0.060 (n=5) | 0.286 ± 0.005 (n=5) |
| M5_mace_zeroshot | 0.341 ± 0.057 (n=5) | 0.319 ± 0.053 (n=5) | 0.298 ± 0.000 (n=5) |

## Degradation vs random split (MAE ratio)

| Model | composition / random | ood_mnnico / random |
|---|---|---|
| M0_mean | 0.98× | 0.94× |
| M1_magpie_xgb | 1.13× | 1.09× |
| M2_cgcnn | 1.14× | 2.01× |
| M2b_cgcnn_phys | 1.11× | 1.95× |
| M3_siamese_cgcnn | 1.10× | 2.23× |
| M3b_siamese_phys | 1.11× | 1.91× |
| M3b_siamese_phys_ens5 | — | 2.03× |
| M4_mace_head | 1.13× | 1.34× |
| M4d_mace_delta | 1.06× | 1.04× |
| M4d_mace_delta_ens5 | 1.08× | 1.06× |
| M5_mace_zeroshot | 0.93× | 0.84× |


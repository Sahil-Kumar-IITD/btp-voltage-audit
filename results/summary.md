# Results summary

Test MAE in volts vs Materials Project GGA+U average voltage; mean ± std over seeds.

## MAE (V)

| Model | random | composition | ood_mnnico |
|---|---|---|---|
| M0_mean | 0.892 ± 0.039 (n=5) | 0.871 ± 0.044 (n=5) | 0.837 ± 0.005 (n=5) |
| M1_magpie_xgb | 0.449 ± 0.028 (n=5) | 0.506 ± 0.049 (n=5) | 0.491 ± 0.013 (n=5) |
| M2_cgcnn | 0.419 ± 0.029 (n=5) | 0.477 ± 0.056 (n=5) | 0.843 ± 0.214 (n=5) |

## RMSE (V)

| Model | random | composition | ood_mnnico |
|---|---|---|---|
| M0_mean | 1.134 ± 0.041 (n=5) | 1.119 ± 0.061 (n=5) | 1.040 ± 0.004 (n=5) |
| M1_magpie_xgb | 0.671 ± 0.057 (n=5) | 0.705 ± 0.056 (n=5) | 0.639 ± 0.013 (n=5) |
| M2_cgcnn | 0.628 ± 0.055 (n=5) | 0.705 ± 0.080 (n=5) | 1.078 ± 0.242 (n=5) |

## Degradation vs random split (MAE ratio)

| Model | composition / random | ood_mnnico / random |
|---|---|---|
| M0_mean | 0.98× | 0.94× |
| M1_magpie_xgb | 1.13× | 1.09× |
| M2_cgcnn | 1.14× | 2.01× |


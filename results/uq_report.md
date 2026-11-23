# Phase 8 — uncertainty quantification with deep ensembles

σ = spread of the ensemble members, rescaled by one factor fitted on the validation set only. Test metrics, mean ± s.d. over seeds.

## M3b_siamese_phys — ensemble of 5

| Metric | Random (n=5) | OOD (Mn/Ni/Co) (n=5) | Ideal |
|---|---|---|---|
| MAE ensemble mean (V) | 0.342 ± 0.022 | 0.696 ± 0.018 | lower |
| MAE single member (V) | 0.362 ± 0.022 | 0.708 ± 0.019 | lower |
| Mean σ after recalibration (V) | 0.649 ± 0.126 | 0.699 ± 0.116 | ≈ RMSE |
| Recalibration factor s | 4.399 ± 0.959 | 4.179 ± 1.152 | 1 |
| NLL | 0.831 ± 0.269 | 1.870 ± 0.317 | lower |
| Coverage of 68% interval | 0.810 ± 0.058 | 0.490 ± 0.072 | 0.68 |
| Coverage of 95% interval | 0.937 ± 0.030 | 0.807 ± 0.072 | 0.95 |
| Miscalibration area | 0.112 ± 0.059 | 0.129 ± 0.050 | 0 |
| Spearman ρ(|error|, σ) | 0.361 ± 0.064 | 0.162 ± 0.044 | > 0 |
| MAE of most-confident 50% (V) | 0.230 ± 0.025 | 0.614 ± 0.025 | lower |

**OOD detection:** AUROC of σ for withheld Mn/Ni/Co test electrodes vs in-distribution validation electrodes = **0.611 ± 0.065** (0.5 = uncertainty cannot tell them apart, 1 = perfect).

| OOD element | n | mean σ (V) | MAE (V) |
|---|---|---|---|
| Mn | 647 | 0.673 | 0.779 |
| Ni | 255 | 0.759 | 0.701 |
| Co | 355 | 0.683 | 0.487 |

![uq M3b_siamese_phys](figures/uq_M3b_siamese_phys.png)

## M4d_mace_delta — ensemble of 5

| Metric | Random (n=5) | Composition-aware (n=5) | OOD (Mn/Ni/Co) (n=5) | Ideal |
|---|---|---|---|---|
| MAE ensemble mean (V) | 0.160 ± 0.013 | 0.173 ± 0.028 | 0.170 ± 0.005 | lower |
| MAE single member (V) | 0.168 ± 0.012 | 0.179 ± 0.029 | 0.176 ± 0.005 | lower |
| Mean σ after recalibration (V) | 0.416 ± 0.191 | 0.413 ± 0.055 | 0.284 ± 0.070 | ≈ RMSE |
| Recalibration factor s | 7.400 ± 3.319 | 7.596 ± 1.574 | 5.228 ± 1.306 | 1 |
| NLL | 0.433 ± 0.173 | 0.318 ± 0.327 | 1.232 ± 0.965 | lower |
| Coverage of 68% interval | 0.878 ± 0.068 | 0.893 ± 0.038 | 0.787 ± 0.073 | 0.68 |
| Coverage of 95% interval | 0.966 ± 0.020 | 0.967 ± 0.018 | 0.914 ± 0.037 | 0.95 |
| Miscalibration area | 0.199 ± 0.090 | 0.197 ± 0.040 | 0.112 ± 0.051 | 0 |
| Spearman ρ(|error|, σ) | 0.318 ± 0.040 | 0.333 ± 0.034 | 0.241 ± 0.024 | > 0 |
| MAE of most-confident 50% (V) | 0.112 ± 0.021 | 0.119 ± 0.015 | 0.137 ± 0.005 | lower |

**OOD detection:** AUROC of σ for withheld Mn/Ni/Co test electrodes vs in-distribution validation electrodes = **0.526 ± 0.053** (0.5 = uncertainty cannot tell them apart, 1 = perfect).

| OOD element | n | mean σ (V) | MAE (V) |
|---|---|---|---|
| Mn | 647 | 0.285 | 0.148 |
| Ni | 255 | 0.311 | 0.179 |
| Co | 355 | 0.258 | 0.213 |

![uq M4d_mace_delta](figures/uq_M4d_mace_delta.png)


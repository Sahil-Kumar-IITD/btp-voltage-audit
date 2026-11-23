# Phase 9.2 — screening MP Li electrodes by predicted energy density

2665 electrodes, each predicted out-of-fold (5-fold CV over composition groups; 5 members per model; σ rescaled on an inner validation set of each fold).
Capacity: formula arithmetic (exact given both end members). E = V × Q (Wh/kg). M1 parameters: median of tuned random-split params.

M4d inherits the Phase 7b caveat (MACE-MP-0 pretrained on these structures); M1 is the leak-free reference.

## Out-of-fold voltage accuracy (V)

| Model | MAE all | MAE Co-free | MAE with Mn/Ni/Co | 95% coverage V | Spearman ρ(abs err, σ) |
|---|---|---|---|---|---|
| M4D | 0.160 | 0.155 | 0.151 | 0.969 | 0.291 |
| M1 | 0.478 | 0.499 | 0.357 | 0.952 | 0.277 |

## Ranking by energy density (Wh/kg)

recall@k = share of the true DFT top-k that the model's top-k recovers (random ranking ≈ k/N).

| Model | Ranking by | MAE E | Spearman ρ(E) | recall@25 | recall@50 | recall@100 | Co-free recall@25 | Co-free recall@50 | Co-free recall@100 |
|---|---|---|---|---|---|---|---|---|---|
| M4D | mean | 17 | 0.992 | 0.96 | 0.96 | 0.94 | 0.96 | 0.94 | 0.93 |
| M4D | lower 95% bound | 17 | 0.992 | 0.84 | 0.84 | 0.82 | 0.80 | 0.82 | 0.83 |
| M1 | mean | 57 | 0.950 | 0.72 | 0.86 | 0.77 | 0.68 | 0.88 | 0.80 |
| M1 | lower 95% bound | 57 | 0.950 | 0.20 | 0.26 | 0.48 | 0.20 | 0.34 | 0.55 |

Random-ranking baseline: recall@k ≈ k/N = 0.019 for k = 50.
Capacity is exact, so much of the energy ranking is decided by capacity alone. The harder test is ranking by voltage:

| Model | Spearman ρ(V) | V recall@25 | V recall@50 | V recall@100 | Co-free V recall@25 | Co-free V recall@50 | Co-free V recall@100 |
|---|---|---|---|---|---|---|---|
| M4D | 0.965 | 0.68 | 0.64 | 0.76 | 0.68 | 0.62 | 0.81 |
| M1 | 0.773 | 0.20 | 0.38 | 0.49 | 0.32 | 0.46 | 0.47 |

## DFT top-15 by energy density and where each model ranks them

| Discharged | Charged | V DFT | Q | E DFT | rank M4D | rank M1 |
|---|---|---|---|---|---|---|
| Li3ClO | ClO | 4.30 | 1112 | 4783 | 1 | 1 |
| Li3CrF6 | CrF6 | 5.02 | 430 | 2161 | 2 | 2 |
| Li2MnF4 | MnF4 | 4.84 | 370 | 1792 | 3 | 11 |
| Li2MnF4 | MnF4 | 4.84 | 370 | 1790 | 4 | 11 |
| Li3VF5 | VF5 | 3.59 | 482 | 1729 | 7 | 5 |
| Li3VF5 | VF5 | 3.58 | 482 | 1727 | 5 | 5 |
| Li3VF5 | VF5 | 3.57 | 482 | 1720 | 6 | 5 |
| Li2NiO2 | NiO2 | 3.28 | 513 | 1683 | 8 | 7 |
| Li2NiO2 | NiO2 | 3.08 | 513 | 1577 | 17 | 7 |
| Li2VF5 | VF5 | 4.59 | 335 | 1539 | 10 | 14 |
| Li2FeO2 | FeO2 | 2.84 | 527 | 1497 | 9 | 28 |
| Li2VOF3 | VOF3 | 3.82 | 389 | 1486 | 12 | 33 |
| Li2VF5 | VF5 | 4.42 | 335 | 1482 | 11 | 14 |
| Li2VOF3 | VOF3 | 3.80 | 389 | 1477 | 13 | 33 |
| Li2VOF3 | VOF3 | 3.76 | 389 | 1462 | 15 | 33 |

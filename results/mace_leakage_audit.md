# MACE-MP-0 pretraining-leakage audit (Phase 7b)

Membership source: MP API first task completion date <= 2022-09-30.
Structures in MPtrj: **5330 / 5330**. Electrodes: seen (both structures in MPtrj) **2665**, unseen (neither) **0**, mixed **0**.

## M5 zero-shot error by group (all 2,665 electrodes)

| Group | n | MAE (V) | mean signed error (V) | MAE without Mn/Ni/Co | MAE with Mn/Ni/Co |
|---|---|---|---|---|---|
| seen | 2665 | 0.198 | -0.014 | 0.212 (n=1540) | 0.178 (n=1125) |

## Like-for-like: random-split test electrodes covered by every model (n = 1042)

Per-electrode MAE averaged over the seeds in which it was a test electrode. Δ = MAE(unseen) − MAE(seen), bootstrap 95% CI.

| Model | MAE seen | MAE unseen | Δ unseen − seen (95% CI) |
|---|---|---|---|
| M5_mace_zeroshot | 0.213 (n=1042) | nan (n=0) | too few electrodes |
| M4d_mace_delta | 0.170 (n=1042) | nan (n=0) | too few electrodes |
| M1_magpie_xgb | 0.448 (n=1042) | nan (n=0) | too few electrodes |
| M3b_siamese_phys | 0.357 (n=1042) | nan (n=0) | too few electrodes |

## Verdict

**Too few unseen electrodes to test** (unseen: 0). Nearly all structures are in MACE-MP-0's training data: treat M4/M5 results as in-sample with respect to pretraining.

_MPtrj = Materials Project 2022.9 GGA/GGA+U relaxation trajectories (CHGNet; used to train MACE-MP-0)._

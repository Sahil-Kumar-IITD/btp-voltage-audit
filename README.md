# BTP — Leakage, OOD and Uncertainty Audit of Li-ion Cathode Voltage Prediction

Sahil (2023ES10108), Energy Science & Engineering, IIT Delhi.
Code and results for **Phase 0 → Phase 9**: data, frozen splits, baselines, graph networks, the MACE-MP-0 foundation model, uncertainty, and screening.

---

## Results

2,665 lithium cathodes from the Materials Project. Voltage error is the test MAE in volts against DFT, mean ± s.d. over 5 seeds.

| Model | Random split | Composition-aware split | Unseen Mn/Ni/Co |
|---|---|---|---|
| M0 mean of the training set | 0.892 ± 0.039 | 0.871 ± 0.044 | 0.837 ± 0.005 |
| M1 XGBoost on composition | 0.449 ± 0.028 | 0.506 ± 0.049 | **0.491 ± 0.013** |
| M2 CGCNN | 0.419 ± 0.029 | 0.477 ± 0.056 | 0.843 ± 0.214 |
| M3b Siamese CGCNN, physical atom features | **0.362 ± 0.026** | **0.401 ± 0.039** | 0.691 ± 0.046 |
| M4d MACE-MP-0 with learned correction* | 0.168 ± 0.012 | 0.179 ± 0.026 | 0.174 ± 0.008 |

Bold marks the best model without pretraining. *MACE-MP-0 was pretrained on these same structures, so its row is not a clean test ([audit](results/mace_leakage_audit.md)).

- **Unseen chemistry is the hard case.** The best graph network beats XGBoost on random and composition-aware splits, but loses to it on Mn/Ni/Co cathodes it never saw in training.
- **Capacity needs no learning.** Once both formulas are known, simple arithmetic reproduces it exactly ([report](results/capacity_report.md)).
- **Screening.** Ranked by energy density, XGBoost recovers 43 of the true top 50 cathodes. Exact capacity does much of that work: ranked by voltage alone it recovers 19 ([report](results/screening_report.md)).

More: [model comparison](results/model_comparison.md) · [uncertainty](results/uq_report.md) · [screening tool](results/screening_tool.html) (download and open in a browser)

![Predicted against DFT voltage, Siamese CGCNN](results/figures/parity_M3b_siamese_phys.png)

---

## 0. Setup (once)

```bash
conda create -n btp python=3.11 -y && conda activate btp
pip install -r requirements.txt
# GPU machine: install torch for your CUDA version from pytorch.org instead
pip freeze > requirements.lock.txt

cp .env.example .env          # paste your Materials Project API key into .env
git init && git add -A && git commit -m "Phase 0 scaffold"
```

**First, prove the code runs on your machine** (fake data, no key, ~5 min):

```bash
./smoke_test.sh
```

Ends with `SMOKE TEST PASSED`. Then `rm -rf data_smoke`.

On Colab: use `notebooks/colab_finish_phase4.ipynb` (reuses your downloaded data and the frozen splits).

---

## 1. Run order

| Step | Command | Output | Check |
|---|---|---|---|
| 1.1 + 1.3 | `python src/fetch_data.py` | `data/raw/`, `data/structures/` | Prints MP database version → **write it in thesis** |
| 1.2 + 1.4 | `python src/clean_data.py` | `data/li_electrodes.parquet`, `results/cleaning_log.csv` | Final N ≈ 3,000–4,500 |
| 1.5 | `python src/eda.py` | `results/eda_summary.md`, 4 figures | **Checkpoint 1**: N, voltage spread, Mn/Ni/Co count |
| 2 | `python src/make_splits.py` | `splits/*.json` (15, read-only), `results/leakage_report.csv` | **Checkpoint 2**: composition leakage = 0 |
| 3.1 | `python src/baseline_mean.py` | `results/baselines.csv` | MAE ≈ "global mean" row of EDA |
| 3.2 | `python src/baseline_composition.py` | `results/baselines.csv` | Random split MAE ≈ 0.35–0.50 V |
| — | `python src/summarize.py` | `results/summary.md`, parity plots | **Checkpoint 3** |
| 4.1 | `python src/build_graphs.py` | `data/graphs/*.pt` | 0 isolated atoms ideally |
| 4.4 | `python src/train_cgcnn.py --overfit 50` | console | **Must print PASS** |
| 4.2 | `python src/train_cgcnn.py --splits random_s42` | `results/gnn.csv` | ≈ 0.28–0.40 V |
| 4.3 | `python src/train_cgcnn.py --splits random` | 5 seeds | **Checkpoint 4**: mean ± std |

Or everything: `./run_phase1-4.sh` (do it step by step the first time — read each output).

The `--splits` flag everywhere accepts `all`, a scheme (`random`, `composition`, `ood_mnnico`) or one split name (`random_s42`).

---

## 2. What each file does

```
configs/default.yaml        every size, path, hyperparameter. Change things HERE, not in code.
configs/smoke.yaml          tiny sizes + isolated folders, for the smoke test only
src/common.py               config, seeding, metrics, result logging (with git commit), split loading
src/fetch_data.py           Phase 1.1/1.3  MP API -> raw JSON + structures   (runs once, refuses to overwrite)
src/clean_data.py           Phase 1.2/1.4  raw -> clean table, logs each dropped row
src/eda.py                  Phase 1.5      figures + summary
src/make_splits.py          Phase 2        3 schemes x 5 seeds, frozen read-only, leakage audit
src/baseline_mean.py        Phase 3.1      M0
src/baseline_composition.py Phase 3.2      M1 Magpie + XGBoost + Optuna  (--sides both -> M1b)
src/build_graphs.py         Phase 4.1      structure -> graph cache (charged AND discharged)
src/cgcnn.py                               CGCNN encoder + regressor, pure PyTorch
src/train_cgcnn.py          Phase 4.2-4.4  M2 training, overfit test
src/summarize.py                           headline table + parity plots from all result CSVs
src/make_mock_data.py                      fake data for the smoke test
```

---

## 3. The rules this code enforces

1. **Data is fetched once.** `fetch_data.py` refuses to overwrite `data/raw/`. Re-fetching can pull a newer MP version and silently break comparability.
2. **Splits are frozen.** Written once, `chmod` read-only, and each stores a fingerprint of the data table. If the table changes, every training script stops with an error.
3. **Every number carries its split.** Result rows log `model, split_scheme, seed, mae, rmse, r2, sizes, timestamp, git commit`.
4. **Test is touched once.** Tuning (Optuna) and early stopping use val only. OOD val is drawn from non-Mn/Ni/Co electrodes, so nothing is tuned on the OOD chemistries.
5. **Train size is matched** (1,500) across all three schemes, so error differences come from the protocol, not data volume.
6. **Per-sample predictions are saved** (`results/predictions/`) for parity plots, error analysis and — in Phase 8 — ensembles.

---

## 4. Design decisions to state in the thesis

**Composition-aware grouping = `pair_union`.** Average voltage depends on two structures. Electrodes are linked if they share a reduced formula on *either* side (charged or discharged); connected components are the groups. Grouping on the discharged formula alone lets a charged framework leak through a different electrode that shares it. The leakage report measures both (`frac_test_discharge_formula_in_train` vs `frac_test_either_side_formula_in_train`) — the gap between them is direct evidence for the paired-target leakage argument (Research Gap 2). Groups larger than half the test size are forced into the training pool, so a single giant component cannot become the whole test set; the count is logged in each split's `meta`.

**OOD test set = every Mn/Ni/Co electrode** (not 250). Its size is whatever the data gives; report it.

**M2 = CGCNN in pure PyTorch, not ALIGNN.** ALIGNN requires DGL, which is fragile to install, and Phase 5's Siamese model must apply one encoder to both structures — straightforward with in-repo code. CGCNN is the canonical crystal-graph baseline. ALIGNN can be added later as a second structural model.

**Target:** Materials Project GGA/GGA+U `average_voltage` vs Li/Li⁺. Errors are agreement with DFT, not experiment.

---

## 5. Troubleshooting

| Symptom | Likely cause |
|---|---|
| `fetch_data.py` field error | mp-api version renamed a field; it retries with all fields automatically |
| Many structures unavailable | Deprecated MP ids; they're dropped and counted in the cleaning log |
| Overfit test FAILs | Graph/target misalignment or batching bug — do not proceed |
| M2 random-split MAE > 0.5 V | Too few epochs, lr too high, or target not standardised; check `results/histories/` |
| "Split was built on a different data table" | Table changed after splits froze. Find out why before doing anything |
| Composition split test size far from 250 | Large formula components; see `meta.largest_group` in the split JSON |

**Interrupted training resumes.** `train_cgcnn.py` writes `results/checkpoints/M2_cgcnn/<split>_RESUME.pt` every 5 epochs. If Colab disconnects or the laptop sleeps, rerun the same command.

## 6. Real dataset facts (MP database 2026.04.13, fetched 21 Sep 2026)

| | |
|---|---|
| Raw Li insertion electrodes | 2,774 |
| Dropped: voltage outside [0, 6] V | 102 |
| Dropped: structure unavailable (deprecated ids) | 7 |
| **Final N** | **2,665** |
| Contain Mn/Ni/Co | 1,125 (42.2%) |
| Split sizes (all schemes) | train 1,320 / val 220 (brief asked 1,500/250; impossible because only 1,540 non-Mn/Ni/Co electrodes exist) |
| Random-split leakage | 35% single-side, 44% either-side formula overlap |

`battery_id` is no longer served by the MP API; `clean_data.py` builds it as `<id_charge>__<id_discharge>`.

---

## Phase 5 — M3 Siamese CGCNN (RQ4: does encoding both structures help?)

| Step | Command | Output | Check |
|---|---|---|---|
| 5.0 | `python src/check_db_version.py` | `results/db_version_check.json` | Verdict `IDENTICAL` → results hold on the latest MP release |
| 5.1 | `python src/train_siamese.py --overfit 50` | console | **Must print PASS** |
| 5.2 | `python src/train_siamese.py --splits random_s42` | `results/gnn.csv` | ≈ 0.3–0.45 V (M2: 0.441 V) |
| 5.3 | `python src/train_siamese.py --splits all` | 15 rows `M3_siamese_cgcnn` | Rerun the same command after a disconnect |
| 5.4 | `python src/compare_models.py` | `results/model_comparison.md` | MAE, skill, paired t-tests, per-element OOD |
| opt | `python src/train_siamese.py --splits all --combine diff` | rows `M3d_siamese_diff` | Ablation: difference-only head |

Colab: `notebooks/colab_phase5.ipynb`.

```
src/siamese.py           M3 model: ONE shared CGCNNEncoder (from cgcnn.py) on charged + discharged graphs,
                         stacked into a single batch so both sides share BatchNorm statistics;
                         head on [h_dis, h_chg, h_dis - h_chg]
src/train_siamese.py     identical protocol to train_cgcnn.py (same splits, hyperparameters, optimiser,
                         early stopping, resume-every-5-epochs); skips splits already logged
src/compare_models.py    RQ4 tables + paired t-tests on identical splits
src/check_db_version.py  diffs the pinned MP data against the live database; never touches data/raw
```

**Database policy.** All results stay on the pinned MP v2026.04.13 table. Re-fetching would change the
table fingerprint and break comparability with M0–M2. The live release (v2026.09.28, 19 Oct 2026) changes
only GGA_GGA+U_R2SCAN mixed-hull thermo data; insertion electrodes are unchanged since v2025.09.25.
`check_db_version.py` verifies this electrode by electrode.

---

## Phase 6 — M2b: physical atom features (RQ3 mechanism)

M2/M3 start each atom from a learned vector (`nn.Embedding`). Under the OOD protocol Mn/Ni/Co never
appear in training, so their vectors are never updated. M2b/M3b replace the embedding with the same
22 Magpie elemental properties M1 uses, through one shared linear layer.

| Step | Command | Output |
|---|---|---|
| 6.0 | `python src/embedding_audit.py` | `results/embedding_audit.md`: are unseen-element vectors still at random init? |
| 6.1 | `python src/train_physical.py --model m2b --overfit 50` | must print PASS |
| 6.2 | `python src/train_physical.py --model m2b --splits all` | rows `M2b_cgcnn_phys` |
| 6.3 | `python src/train_physical.py --model m3b --splits all` | rows `M3b_siamese_phys` |
| 6.4 | `python src/compare_models.py` | `results/model_comparison.md` |

Colab: `notebooks/colab_phase6_m2b.ipynb`.

---

## Phase 7 — MACE-MP-0 foundation model (RQ5)

| Step | Command | Output |
|---|---|---|
| 7.1 | `python src/mace_features.py` | `data/features/mace_medium_sp.pt`: energies, pooled descriptors, mu_Li (resumable) |
| 7.2 | `python src/mace_zeroshot.py` | M5: zero-shot voltage, `results/mace_zeroshot.md` |
| 7.3 | `python src/train_mace_head.py --splits all` | M4: frozen descriptors + head |
| 7.4 | `python src/train_mace_head.py --splits all --delta` | M4d: learns V_DFT − V_MACE |

Zero-shot voltage: V = −[E(Li_x2 H) − E(Li_x1 H) − (x2 − x1)·mu_Li] / (x2 − x1), per host formula unit.
Sanity check: LiCoO2/CoO2 relaxed with MACE-MP-0 medium gives 3.28 V (DFT GGA+U ≈ 4 V).
Caveat: MACE-MP-0 was trained on MPtrj (Materials Project 2022.9 release), so most of these structures were likely
seen in pretraining; M4/M5 are not a clean out-of-distribution test.

Colab: `notebooks/colab_phase7_mace.ipynb`.

### Phase 7b — pretraining-leakage audit

`python src/mace_leakage_audit.py` reads only the id column of the official MPtrj parquet
(Materials Project S3), marks each structure as in / not in MACE-MP-0's training data, and compares
M5/M4d errors on seen vs unseen electrodes against M1 and M3b (difference-in-differences, bootstrap
95% CIs, random-split predictions only). Fallback: `--method dates` (MP API first-calculation date
vs the 2022-09 MPtrj snapshot). Output: `results/mace_leakage_audit.md`. Colab: `notebooks/colab_phase7b_leakage.ipynb`.

---

## Phase 8 — uncertainty quantification (deep ensembles)

| Step | Command | Output |
|---|---|---|
| 8.1 | `python src/train_ensemble.py --model m3b --members 5 --splits random` (then `ood_mnnico`) | `results/ensembles/M3b_siamese_phys/<split>/member<k>.csv` |
| 8.1 | `python src/train_ensemble.py --model m4d --members 5 --splits all` | `results/ensembles/M4d_mace_delta/...` |
| 8.2 | `python src/uq_analysis.py` | `results/uq_report.md`, `results/figures/uq_*.png`, rows `<model>_ens5` |

Member k uses seed = split seed + 1000k; M3b member 0 is the Phase 6 checkpoint. σ = member spread,
rescaled by one factor fitted on validation only. Metrics: NLL, 68/95% coverage, miscalibration area,
Spearman ρ(|error|, σ), MAE of the most-confident 50%, OOD AUROC (Mn/Ni/Co test vs in-distribution val).
Colab: `notebooks/colab_phase8_uq.ipynb`.

---

## Phase 9 — capacity audit and screening tool

| Step | Command | Output |
|---|---|---|
| 9.1 | `python src/capacity_audit.py --model analytic\|m0\|m1\|m1b\|m2b\|m3b` | `results/capacity.csv`, `results/predictions/C_*/` |
| 9.1 | `python src/capacity_audit.py --report` | `results/capacity_report.md`, `results/figures/capacity_skill.png` |
| 9.2 | `python src/screening.py` | `results/screening_predictions.csv`, `results/screening_report.md` |
| 9.3 | `python src/build_screening_tool.py [--split DIR]` | `results/screening_tool.html` (self-contained) or `DIR/index.html + data.json` |

Capacity uses the same 15 frozen splits. `C_analytic` computes Q = F·Δx / M(lithiated formula unit) from the two
formulas with no learning, which tests whether capacity is a learning problem at all once both end members are known.
Screening predicts every electrode out of fold (5-fold CV over pair_union composition groups) with M4d and M1
ensembles, rescales σ on an inner validation set, and ranks by E = V × Q. Recall@k against the DFT ranking is reported
for all electrodes and for Co-free ones. Colab: `notebooks/colab_phase9.ipynb`.

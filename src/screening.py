"""PHASE 9.2: screening — rank every MP Li electrode by predicted energy density, with error bars.

Every electrode gets an OUT-OF-FOLD prediction: grouped 5-fold cross-validation over the
composition groups (pair_union, the same grouping as the composition-aware split), so no
electrode is ever predicted by a model that saw its own composition group.

  voltage   M4d ensemble (MACE-MP-0 + learned correction, K members; σ = member spread × s,
            s fitted on an inner validation set of each fold)                       -> v_m4d, sigma_v_m4d
            M1 ensemble (Magpie + XGBoost, K bagged members, same recalibration)     -> v_m1, sigma_v_m1
  capacity  formula arithmetic (exact given both end members; Phase 9.1)              -> q
  energy    E = V × Q (Wh/kg),  σ_E = σ_V × Q

Outputs  results/screening_predictions.csv   one row per electrode (DFT and predicted values)
         results/screening_report.md          OOF accuracy, ranking quality (recall@k, Spearman),
                                              interval coverage, mean vs lower-bound ranking
Usage    python src/screening.py [--folds 5] [--members 5]
Then     python src/build_screening_tool.py   -> results/screening_tool.html
Note     M4d values inherit the Phase 7b caveat: MACE-MP-0 was pretrained on these MP structures.
         M1 is the leak-free reference.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, load_config, load_table, set_seed  # noqa: E402

SEED_STRIDE = 1000
KS = (25, 50, 100)
DEFAULT_XGB = {"max_depth": 6, "learning_rate": 0.05, "subsample": 0.8, "colsample_bytree": 0.6,
               "min_child_weight": 3.0, "reg_lambda": 1.0, "reg_alpha": 0.01}


# --------------------------------------------------------------------------- folds
def grouped_folds(df, cfg, n_folds, seed=0):
    """Assign whole composition groups to folds, largest first, always to the emptiest fold."""
    from make_splits import group_labels
    g = pd.Series(group_labels(df, cfg["splits"]["composition_group_key"]), index=df.index)
    sizes = g.value_counts()
    rng = np.random.default_rng(seed)
    order = sorted(sizes.index, key=lambda k: (-sizes[k], rng.random()))
    load, fold_of = np.zeros(n_folds), {}
    for k in order:
        f = int(np.argmin(load))
        fold_of[k] = f
        load[f] += sizes[k]
    return g.map(fold_of).to_numpy(), g.to_numpy()


def inner_val(groups, idx, frac, seed):
    rng = np.random.default_rng(seed)
    gs = np.unique(groups[idx])
    pick = set(rng.choice(gs, size=max(1, int(round(frac * len(gs)))), replace=False))
    m = np.array([groups[i] in pick for i in idx])
    return idx[~m], idx[m]


def recal(y, mu, sig):
    sig = np.maximum(sig, 1e-6)
    return float(np.sqrt(np.mean(((y - mu) / sig) ** 2)))


# --------------------------------------------------------------------------- models
def m4d_fold(cfg, df, tr, va, te, K, dev, cache, vm):
    import torch
    from train_mace_head import features, fit
    rows = {"tr": df.iloc[tr], "va": df.iloc[va], "te": df.iloc[te]}
    X = {k: features(r, cache) for k, r in rows.items()}
    mu, sd = X["tr"].mean(0), X["tr"].std(0) + 1e-6
    X = {k: (v - mu) / sd for k, v in X.items()}
    fill = float(rows["tr"]["average_voltage"].mean())
    base = {k: np.nan_to_num(vm.reindex(r["battery_id"]).to_numpy(), nan=fill) for k, r in rows.items()}
    ytr = rows["tr"]["average_voltage"].to_numpy() - base["tr"]
    yva = rows["va"]["average_voltage"].to_numpy() - base["va"]
    ym, ys = ytr.mean(), ytr.std() + 1e-9
    P = {"va": [], "te": []}
    for k in range(K):
        model, _ = fit(cfg, X["tr"], (ytr - ym) / ys, X["va"], (yva - ym) / ys, 7 + k * SEED_STRIDE, dev)
        with torch.no_grad():
            for s in P:
                P[s].append(model(torch.tensor(X[s], device=dev)).cpu().numpy() * ys + ym + base[s])
    return {s: np.array(v) for s, v in P.items()}


def m1_fold(X, y, tr, va, te, K, params):
    from baseline_composition import make_model
    P = {"va": [], "te": []}
    for k in range(K):
        rng = np.random.default_rng(11 + k * SEED_STRIDE)
        boot = rng.choice(tr, size=len(tr), replace=True)        # bagging gives the members diversity
        m = make_model(params, 11 + k * SEED_STRIDE)
        m.fit(X[boot], y[boot], eval_set=[(X[va], y[va])], verbose=False)
        P["va"].append(m.predict(X[va]))
        P["te"].append(m.predict(X[te]))
    return {s: np.array(v) for s, v in P.items()}


def m1_params(cfg):
    p = cfg["paths"]["results_dir"] / "best_params" / "M1_magpie_xgb.json"
    if not p.exists():
        return DEFAULT_XGB, "defaults"
    allp = json.loads(p.read_text())
    rows = [v for k, v in allp.items() if k.startswith("random")] or list(allp.values())
    keys = [k for k in DEFAULT_XGB if all(k in r for r in rows)]
    med = {k: float(np.median([r[k] for r in rows])) for k in keys}
    if "max_depth" in med:
        med["max_depth"] = int(round(med["max_depth"]))
    return {**DEFAULT_XGB, **med}, "median of tuned random-split params"


# --------------------------------------------------------------------------- report
def topk_recall(score, truth, k, mask=None):
    s, t = (score, truth) if mask is None else (score[mask], truth[mask])
    if len(s) < k:
        return float("nan")
    a = set(np.argsort(-s)[:k])
    b = set(np.argsort(-t)[:k])
    return len(a & b) / k


def write_report(cfg, out, models, info):
    co_free = ~out["elements_discharge"].str.split("|").map(lambda e: "Co" in e).to_numpy()
    mnico = out["contains_ood"].to_numpy().astype(bool)
    e_true = out["e_dft"].to_numpy()
    L = ["# Phase 9.2 — screening MP Li electrodes by predicted energy density", "",
         f"{len(out)} electrodes, each predicted out-of-fold ({info['folds']}-fold CV over composition groups; "
         f"{info['members']} members per model; σ rescaled on an inner validation set of each fold).",
         f"Capacity: formula arithmetic (exact given both end members). E = V × Q (Wh/kg). M1 parameters: {info['m1_params']}.",
         "", "M4d inherits the Phase 7b caveat (MACE-MP-0 pretrained on these structures); M1 is the leak-free reference.", "",
         "## Out-of-fold voltage accuracy (V)", "",
         "| Model | MAE all | MAE Co-free | MAE with Mn/Ni/Co | 95% coverage V | Spearman ρ(abs err, σ) |", "|---|---|---|---|---|---|"]
    for m in models:
        v, s = out[f"v_{m}"].to_numpy(), out[f"sigma_v_{m}"].to_numpy()
        err = np.abs(v - out["v_dft"].to_numpy())
        cov = float(np.mean(err <= 1.96 * s))
        rho = stats.spearmanr(err, s).statistic
        L.append(f"| {m.upper()} | {err.mean():.3f} | {err[co_free].mean():.3f} | {err[mnico].mean():.3f} | {cov:.3f} | {rho:.3f} |")

    L += ["", "## Ranking by energy density (Wh/kg)", "",
          "recall@k = share of the true DFT top-k that the model's top-k recovers (random ranking ≈ k/N).", "",
          "| Model | Ranking by | MAE E | Spearman ρ(E) | " + " | ".join(f"recall@{k}" for k in KS)
          + " | " + " | ".join(f"Co-free recall@{k}" for k in KS) + " |", "|---|---|---|---|" + "---|" * (2 * len(KS))]
    for m in models:
        e, se = out[f"e_{m}"].to_numpy(), out[f"sigma_e_{m}"].to_numpy()
        for how, score in (("mean", e), ("lower 95% bound", e - 1.96 * se)):
            r = [topk_recall(score, e_true, k) for k in KS]
            rc = [topk_recall(score, e_true, k, co_free) for k in KS]
            L.append(f"| {m.upper()} | {how} | {np.mean(np.abs(e - e_true)):.0f} | {stats.spearmanr(e, e_true).statistic:.3f} | "
                     + " | ".join(f"{x:.2f}" for x in r) + " | " + " | ".join(f"{x:.2f}" for x in rc) + " |")
    L += ["", f"Random-ranking baseline: recall@k ≈ k/N = {KS[1] / len(out):.3f} for k = {KS[1]}.",
          "Capacity is exact, so much of the energy ranking is decided by capacity alone. The harder test is ranking by voltage:", "",
          "| Model | Spearman ρ(V) | " + " | ".join(f"V recall@{k}" for k in KS) + " | " + " | ".join(f"Co-free V recall@{k}" for k in KS) + " |",
          "|---|---|" + "---|" * (2 * len(KS))]
    v_true = out["v_dft"].to_numpy()
    for m in models:
        v = out[f"v_{m}"].to_numpy()
        L.append(f"| {m.upper()} | {stats.spearmanr(v, v_true).statistic:.3f} | "
                 + " | ".join(f"{topk_recall(v, v_true, k):.2f}" for k in KS) + " | "
                 + " | ".join(f"{topk_recall(v, v_true, k, co_free):.2f}" for k in KS) + " |")
    L += [""]

    top = out.sort_values("e_dft", ascending=False).head(15)
    L += ["## DFT top-15 by energy density and where each model ranks them", "",
          "| Discharged | Charged | V DFT | Q | E DFT | " + " | ".join(f"rank {m.upper()}" for m in models) + " |",
          "|---|---|---|---|---|" + "---|" * len(models)]
    ranks = {m: out[f"e_{m}"].rank(ascending=False).astype(int) for m in models}
    for i, r in top.iterrows():
        L.append(f"| {r.formula_discharge} | {r.formula_charge} | {r.v_dft:.2f} | {r.q:.0f} | {r.e_dft:.0f} | "
                 + " | ".join(str(ranks[m][i]) for m in models) + " |")
    p = cfg["paths"]["results_dir"] / "screening_report.md"
    p.write_text("\n".join(L) + "\n")
    print("\n".join(L))
    print(f"\nSaved -> {p.relative_to(ROOT)}")


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--members", type=int, default=5)
    ap.add_argument("--models", default="m4d,m1")
    ap.add_argument("--report-only", action="store_true")
    args = ap.parse_args()
    cfg = load_config(args.config)
    rdir = cfg["paths"]["results_dir"]
    models = [m for m in args.models.split(",") if m]
    info = {"folds": args.folds, "members": args.members, "m1_params": "—"}
    out_path = rdir / "screening_predictions.csv"
    if args.report_only:
        write_report(cfg, pd.read_csv(out_path), models, json.loads((rdir / "screening_meta.json").read_text()))
        return

    import torch
    from capacity_audit import analytic_column
    df = load_table(cfg).reset_index(drop=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    fold, groups = grouped_folds(df, cfg, args.folds)
    print(f"[9.2] screening {len(df)} electrodes | {args.folds} grouped folds "
          f"(sizes {np.bincount(fold).tolist()}) | models {models} | device={dev}")

    q = analytic_column(df).to_numpy()
    if "capacity_grav" in df:
        q = np.where(np.isnan(q), pd.to_numeric(df["capacity_grav"], errors="coerce").to_numpy(), q)
    y = df["average_voltage"].to_numpy()
    res = {m: {"mu": np.full(len(df), np.nan), "sig": np.full(len(df), np.nan), "s": []} for m in models}

    if "m4d" in models:
        from mace_features import load_cache
        cache = load_cache(cfg, "medium", False)
        vm = pd.read_csv(cfg["paths"]["features_dir"] / "mace_voltage_medium_sp.csv").set_index("battery_id")["v_mace"]
    if "m1" in models:
        from baseline_composition import build_X
        Xm1 = build_X(cfg, df, "discharge").to_numpy()
        params, info["m1_params"] = m1_params(cfg)

    for f in range(args.folds):
        te = np.where(fold == f)[0]
        tr, va = inner_val(groups, np.where(fold != f)[0], 0.15, seed=f)
        set_seed(f)
        for m in models:
            P = m4d_fold(cfg, df, tr, va, te, args.members, dev, cache, vm) if m == "m4d" else m1_fold(Xm1, y, tr, va, te, args.members, params)
            mu_va, sd_va = P["va"].mean(0), P["va"].std(0, ddof=1)
            s = recal(y[va], mu_va, sd_va)
            res[m]["mu"][te] = P["te"].mean(0)
            res[m]["sig"][te] = s * np.maximum(P["te"].std(0, ddof=1), 1e-6)
            res[m]["s"].append(s)
            print(f"  fold {f}: {m.upper()} OOF MAE {np.mean(np.abs(res[m]['mu'][te] - y[te])):.3f} V  (s = {s:.2f}, n = {len(te)})")

    keep = ["battery_id", "id_charge", "id_discharge", "formula_charge", "formula_discharge",
            "reduced_formula_discharge", "elements_discharge", "contains_ood", "num_steps",
            "stability_charge", "stability_discharge", "max_delta_volume", "capacity_vol"]
    out = df[[c for c in keep if c in df]].copy()
    out["fold"] = fold
    out["v_dft"] = y
    out["q"] = q
    out["q_dft"] = pd.to_numeric(df.get("capacity_grav", pd.Series(np.nan, index=df.index)), errors="coerce")
    out["e_dft"] = y * q
    for m in models:
        out[f"v_{m}"] = res[m]["mu"]
        out[f"sigma_v_{m}"] = res[m]["sig"]
        out[f"e_{m}"] = res[m]["mu"] * q
        out[f"sigma_e_{m}"] = res[m]["sig"] * q
        info[f"s_{m}"] = [round(x, 3) for x in res[m]["s"]]
    out = out[np.isfinite(out["q"])].reset_index(drop=True)
    out.to_csv(out_path, index=False)
    (rdir / "screening_meta.json").write_text(json.dumps({**info, "models": models}, indent=1))
    print(f"Saved -> {out_path.relative_to(ROOT)} ({len(out)} rows)")
    write_report(cfg, out, models, info)
    print("Next: python src/build_screening_tool.py")


if __name__ == "__main__":
    main()

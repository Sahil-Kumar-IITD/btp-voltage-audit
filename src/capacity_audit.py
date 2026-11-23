"""PHASE 9.1: extend the audit protocols to gravimetric capacity (the second target in the brief).

Target: capacity_grav (mAh/g) from the same MP electrode documents, on the SAME 15 frozen splits.
Models (all logged to results/capacity.csv, predictions under results/predictions/C_<model>/):
  analytic  C_analytic            no learning: Q = F/3.6 * (x_dis - x_chg) / M(Li_x_dis Host), from the two formulas
  m0        C_M0_mean             train-set mean
  m1        C_M1_magpie_xgb       Magpie(discharged formula) -> XGBoost, Optuna-tuned on val
  m1b       C_M1b_magpie_xgb_pair Magpie(discharged, charged, difference) -> XGBoost
  m2b       C_M2b_cgcnn_phys      CGCNN on the discharged structure, physical atom features   (GPU)
  m3b       C_M3b_siamese_phys    Siamese CGCNN on both structures, physical atom features    (GPU)

The analytic row answers a question every capacity-ML paper should ask first: once both
end-member compositions are known, capacity is arithmetic, not a learning problem. The real
ML question is capacity from the discharged material alone (how much Li can be removed).

Usage   python src/capacity_audit.py --model analytic|m0|m1|m1b|m2b|m3b [--splits all] [--n-trials 30]
        python src/capacity_audit.py --report         -> results/capacity_report.md + figure
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, list_splits, load_config, load_split, load_table, log_result, metrics, save_predictions, set_seed, subset  # noqa: E402

TARGET = "capacity_grav"
UNIT = "mAh/g"
CSV = "capacity.csv"
F_MAH = 96485.33212 / 3.6          # mAh per mol of electrons
NAMES = {"analytic": "C_analytic", "m0": "C_M0_mean", "m1": "C_M1_magpie_xgb",
         "m1b": "C_M1b_magpie_xgb_pair", "m2b": "C_M2b_cgcnn_phys", "m3b": "C_M3b_siamese_phys"}
SCHEMES = ["random", "composition", "ood_mnnico"]
LABEL = {"random": "Random", "composition": "Composition-aware", "ood_mnnico": "OOD (Mn/Ni/Co)"}
WHAT = {"C_analytic": "formula arithmetic, no learning", "C_M0_mean": "train mean",
        "C_M1_magpie_xgb": "discharged formula only", "C_M1b_magpie_xgb_pair": "both formulas",
        "C_M2b_cgcnn_phys": "discharged structure only", "C_M3b_siamese_phys": "both structures"}
VOLTAGE_TWIN = {"C_M0_mean": "M0_mean", "C_M1_magpie_xgb": "M1_magpie_xgb", "C_M2b_cgcnn_phys": "M2b_cgcnn_phys",
                "C_M3b_siamese_phys": "M3b_siamese_phys", "C_M1b_magpie_xgb_pair": "M1b_magpie_xgb_pair"}
PAIRS = [("C_M1b_magpie_xgb_pair", "C_M1_magpie_xgb"), ("C_M3b_siamese_phys", "C_M2b_cgcnn_phys"),
         ("C_M2b_cgcnn_phys", "C_M1_magpie_xgb"), ("C_M3b_siamese_phys", "C_M1b_magpie_xgb_pair")]


# --------------------------------------------------------------------------- analytic capacity
def host_and_x(comp):
    """Composition -> (reduced non-Li host formula, Li per host formula unit)."""
    from pymatgen.core import Composition
    host = Composition({el: amt for el, amt in comp.items() if el.symbol != "Li"})
    red, k = host.get_reduced_composition_and_factor()
    return red, comp["Li"] / k


def analytic_capacity(f_chg: str, f_dis: str) -> float:
    """MP convention: Q = F * dx / M, with M the molar mass of the lithiated (discharged) formula unit."""
    from pymatgen.core import Composition, Element
    hc, xc = host_and_x(Composition(f_chg))
    hd, xd = host_and_x(Composition(f_dis))
    if hc.reduced_formula != hd.reduced_formula or xd - xc <= 1e-8:
        return float("nan")
    return F_MAH * (xd - xc) / (hd.weight + xd * Element("Li").atomic_mass)


def analytic_column(df: pd.DataFrame) -> pd.Series:
    return pd.Series([analytic_capacity(a, b) for a, b in zip(df["formula_charge"], df["formula_discharge"])],
                     index=df["battery_id"].to_numpy(), dtype=float)


# --------------------------------------------------------------------------- helpers
def target_table(cfg):
    """The voltage table with the capacity copied into the target column the trainers read."""
    df = load_table(cfg)
    if TARGET not in df:
        sys.exit(f"{TARGET} not in the table - re-run src/clean_data.py")
    df[TARGET] = pd.to_numeric(df[TARGET], errors="coerce")
    tdf = df.copy()
    tdf["average_voltage"] = tdf[TARGET]     # trainers read this column
    return df, tdf


def usable(split: dict, ok: set) -> dict:
    """Same frozen split, minus electrodes without a capacity value (reported, normally none)."""
    return {**split, **{k: [i for i in split[k] if i in ok] for k in ("train", "val", "test")}}


def done_splits(cfg, name) -> set:
    p = cfg["paths"]["results_dir"] / CSV
    if not p.exists():
        return set()
    r = pd.read_csv(p)
    return set(r.loc[r.model == name, "split_name"])


def record(cfg, name, split, ids, y, pred, notes=""):
    m = metrics(y, pred)
    log_result(cfg, CSV, name, split, m, notes=notes, unit=UNIT)
    save_predictions(cfg, name, split, ids, y, pred)


# --------------------------------------------------------------------------- runners
def run_simple(cfg, df, splits, which, ok):
    name = NAMES[which]
    qa = analytic_column(df) if which == "analytic" else None
    if qa is not None:
        print(f"  analytic capacity: {int(qa.notna().sum())}/{len(qa)} electrodes computable")
    y = df.set_index("battery_id")[TARGET]
    for sname in splits:
        split = usable(load_split(cfg, sname, df), ok)
        te = split["test"]
        mu = float(y.loc[split["train"]].mean())
        if which == "m0":
            pred, note = np.full(len(te), mu), ""
        else:
            p = qa.loc[te]
            note = f"fallback_to_train_mean={int(p.isna().sum())}"
            pred = p.fillna(mu).to_numpy()
        record(cfg, name, split, te, y.loc[te].to_numpy(), pred, note)


def run_xgb(cfg, df, splits, which, ok, n_trials, rerun):
    from baseline_composition import build_X, make_model, tune
    name = NAMES[which]
    X = build_X(cfg, df, "discharge" if which == "m1" else "both")
    y = df.set_index("battery_id")[TARGET]
    done = set() if rerun else done_splits(cfg, name)
    print(f"[{name}] {X.shape[1]} features, {n_trials} Optuna trials per split")
    for sname in splits:
        if sname in done:
            print(f"  {sname}: already done, skipping")
            continue
        split = usable(load_split(cfg, sname, df), ok)
        set_seed(split["seed"])
        g = {k: (X.loc[split[k]].to_numpy(), y.loc[split[k]].to_numpy()) for k in ("train", "val", "test")}
        best = tune(*g["train"], *g["val"], split["seed"], n_trials)
        model = make_model(best, split["seed"])
        model.fit(*g["train"], eval_set=[g["val"]], verbose=False)
        record(cfg, name, split, split["test"], g["test"][1], model.predict(g["test"][0]),
               f"trials={n_trials};best_iter={model.best_iteration}")


def run_gnn(cfg, df, tdf, splits, which, ok, epochs, rerun):
    import torch
    from build_graphs import graph_path
    from physical import build_atom_table
    from train_physical import loader, predict, train_one
    name, pair = NAMES[which], which == "m3b"
    graphs = torch.load(graph_path(cfg))
    table = build_atom_table(cfg)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rdir = cfg["paths"]["results_dir"]
    done = set() if rerun else done_splits(cfg, name)
    print(f"[{name}] device={dev}, target={TARGET} ({UNIT})")
    for sname in splits:
        if sname in done:
            print(f"  {sname}: already done, skipping")
            continue
        split = usable(load_split(cfg, sname, df), ok)
        tr, va, te = (subset(tdf, split[k]) for k in ("train", "val", "test"))
        resume = rdir / "checkpoints" / name / f"{sname}_RESUME.pt"
        model, (mu, sd), hist, best_ep = train_one(cfg, table, pair, tr, va, graphs, split["seed"], epochs,
                                                   cfg["cgcnn"]["patience"], dev, log_every=1000, resume_path=resume)
        pred = predict(model, loader(te, graphs, mu, sd, pair), dev, mu, sd)
        record(cfg, name, split, te["battery_id"], te[TARGET].to_numpy(), pred, f"best_epoch={best_ep}")
        for sub in ("histories", "checkpoints"):
            (rdir / sub / name).mkdir(parents=True, exist_ok=True)
        hist.to_csv(rdir / "histories" / name / f"{sname}.csv", index=False)
        torch.save({"state_dict": model.state_dict(), "y_mean": mu, "y_std": sd, "target": TARGET},
                   rdir / "checkpoints" / name / f"{sname}.pt")


# --------------------------------------------------------------------------- report
def report(cfg, df):
    from scipy import stats
    rdir = cfg["paths"]["results_dir"]
    res = pd.read_csv(rdir / CSV).sort_values("timestamp").drop_duplicates(["model", "split_name"], keep="last")
    counts = res.groupby("model")["split_name"].nunique()
    full = counts.max() if len(counts) else 0
    models = [m for m in NAMES.values() if m in counts and counts[m] == full]
    partial = [f"{m} ({counts[m]}/{full} splits)" for m in NAMES.values() if m in counts and counts[m] < full]

    def ms(x):
        x = np.asarray(x, float)
        return "—" if len(x) == 0 else (f"{x.mean():.1f} ± {x.std(ddof=1):.1f}" if len(x) > 1 else f"{x.mean():.1f}")

    def cell(m, s, col="mae"):
        return res[(res.model == m) & (res.split_scheme == s)].sort_values("seed")[col].to_numpy()

    L = ["# Phase 9.1 — gravimetric capacity under the same audit protocols", "",
         f"Target: MP `capacity_grav` ({UNIT}); same 15 frozen splits as voltage. Test metrics, mean ± s.d. over seeds.", ""]
    if partial:
        L += [f"Left out (incomplete): {', '.join(partial)}.", ""]

    # analytic agreement on every electrode
    qa, q = analytic_column(df), df.set_index("battery_id")[TARGET]
    ok = qa.notna() & q.notna()
    d = (qa[ok] - q[ok]).abs()
    L += ["## Is capacity a learning problem? Formula arithmetic vs MP", "",
          f"Q = F·Δx / M(lithiated formula unit), computed from the charged and discharged formulas alone, "
          f"for {int(ok.sum())}/{len(df)} electrodes: MAE **{d.mean():.3f} {UNIT}**, median {d.median():.3f}, "
          f"max {d.max():.2f}; {100 * (d < 1).mean():.1f}% within 1 {UNIT}. "
          f"Capacity spread in the data: mean {q.mean():.0f}, s.d. {q.std():.0f} {UNIT}.", ""]

    L += [f"## Test MAE ({UNIT})", "", "| Model | Input | " + " | ".join(LABEL[s] for s in SCHEMES) + " |",
          "|---|---|" + "---|" * len(SCHEMES)]
    for m in models:
        L.append(f"| {m} | {WHAT[m]} | " + " | ".join(ms(cell(m, s)) for s in SCHEMES) + " |")
    L += ["", f"## R² on test", "", "| Model | " + " | ".join(LABEL[s] for s in SCHEMES) + " |", "|---|" + "---|" * len(SCHEMES)]
    for m in models:
        L.append(f"| {m} | " + " | ".join((f"{cell(m, s, 'r2').mean():.3f}" if len(cell(m, s)) else "—") for s in SCHEMES) + " |")

    # skill vs M0, side by side with the voltage skill of the twin model
    vf = [pd.read_csv(rdir / f) for f in ("baselines.csv", "gnn.csv") if (rdir / f).exists()]
    vres = (pd.concat(vf).sort_values("timestamp").drop_duplicates(["model", "split_name"], keep="last") if vf
            else pd.DataFrame(columns=["model", "split_scheme", "seed", "mae"]))

    def skill(r, m, ref, s):
        a = r[(r.model == m) & (r.split_scheme == s)].set_index("seed")["mae"]
        b = r[(r.model == ref) & (r.split_scheme == s)].set_index("seed")["mae"]
        k = sorted(set(a.index) & set(b.index))
        return None if not k else float(np.mean(1 - a.loc[k] / b.loc[k]))

    fmt = lambda x: "—" if x is None else f"{100 * x:.0f}%"
    L += ["", "## Skill vs M0 (1 − MAE/MAE_M0): capacity | voltage", "",
          "| Model | " + " | ".join(LABEL[s] for s in SCHEMES) + " |", "|---|" + "---|" * len(SCHEMES)]
    for m in models:
        if m == "C_M0_mean":
            continue
        v = VOLTAGE_TWIN.get(m)
        L.append(f"| {m} | " + " | ".join(
            f"{fmt(skill(res, m, 'C_M0_mean', s))} \\| {fmt(skill(vres, v, 'M0_mean', s)) if v else '—'}" for s in SCHEMES) + " |")

    L += ["", "## Degradation OOD / random (MAE ratio)", ""]
    for m in models:
        a, b = cell(m, "ood_mnnico"), cell(m, "random")
        if len(a) and len(b) and b.mean() > 1e-9:
            L.append(f"- {m}: {a.mean() / b.mean():.2f}×")

    L += ["", "## Paired t-tests (identical splits; ΔMAE = first − second)", "",
          "| Comparison | " + " | ".join(LABEL[s] for s in SCHEMES) + " |", "|---|" + "---|" * len(SCHEMES)]
    for a, b in PAIRS:
        if a not in models or b not in models:
            continue
        row = []
        for s in SCHEMES:
            ra = res[(res.model == a) & (res.split_scheme == s)].set_index("seed")["mae"]
            rb = res[(res.model == b) & (res.split_scheme == s)].set_index("seed")["mae"]
            k = sorted(set(ra.index) & set(rb.index))
            if len(k) < 2:
                row.append("—")
                continue
            t, p = stats.ttest_rel(ra.loc[k], rb.loc[k])
            row.append(f"{np.mean(ra.loc[k] - rb.loc[k]):+.1f}, p = {p:.2g}, {int(np.sum(ra.loc[k] < rb.loc[k]))}/{len(k)}")
        L.append(f"| {a} vs {b} | " + " | ".join(row) + " |")

    # OOD per element
    els = df.set_index("battery_id")["elements_discharge"].str.split("|")
    L += ["", f"## OOD MAE by withheld element ({UNIT})", "", "| Element | " + " | ".join(models) + " |", "|---|" + "---|" * len(models)]
    for e in cfg["splits"]["ood_elements"]:
        vals = []
        for m in models:
            errs = []
            for f in sorted((rdir / "predictions" / m).glob("ood_mnnico_s*.csv")):
                p = pd.read_csv(f)
                mask = [e in (els.get(b) or []) for b in p["battery_id"]]
                errs.append(float(np.abs(p["y_pred"] - p["y_true"])[mask].mean()))
            vals.append(f"{np.mean(errs):.1f}" if errs else "—")
        L.append(f"| {e} | " + " | ".join(vals) + " |")

    # figure: skill capacity vs voltage
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        ms_ = [m for m in models if m not in ("C_M0_mean",)]
        fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), sharey=True)
        for ax, s in zip(axes, SCHEMES):
            x = np.arange(len(ms_))
            cs = [skill(res, m, "C_M0_mean", s) for m in ms_]
            vs = [skill(vres, VOLTAGE_TWIN[m], "M0_mean", s) if m in VOLTAGE_TWIN else None for m in ms_]
            ax.bar(x - 0.2, [np.nan if c is None else 100 * c for c in cs], 0.4, label="capacity", color="#2a6fb0")
            ax.bar(x + 0.2, [np.nan if c is None else 100 * c for c in vs], 0.4, label="voltage", color="#e08a2c")
            ax.axhline(0, color="k", lw=0.8)
            ax.set_xticks(x, [m.replace("C_", "").replace("_magpie_xgb", "").replace("_siamese_phys", "").replace("_cgcnn_phys", "") for m in ms_], rotation=30)
            ax.set_title(LABEL[s])
        axes[0].set_ylabel("Skill vs M0 (%)")
        axes[0].legend()
        fig.tight_layout()
        (rdir / "figures").mkdir(parents=True, exist_ok=True)
        fig.savefig(rdir / "figures" / "capacity_skill.png", dpi=150)
        L += ["", "![skill](figures/capacity_skill.png)"]
    except Exception as e:  # figure is optional
        print(f"  (figure skipped: {e})")

    (rdir / "capacity_report.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))
    print(f"\nSaved -> {(rdir / 'capacity_report.md').relative_to(ROOT)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--model", choices=sorted(NAMES))
    ap.add_argument("--splits", default="all")
    ap.add_argument("--n-trials", type=int, default=30)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--rerun", action="store_true")
    ap.add_argument("--report", action="store_true")
    args = ap.parse_args()
    cfg = load_config(args.config)
    df, tdf = target_table(cfg)
    if args.report:
        report(cfg, df)
        return
    if not args.model:
        sys.exit("choose --model or --report")
    ok = set(df.loc[df[TARGET].notna(), "battery_id"])
    if len(ok) < len(df):
        print(f"  note: {len(df) - len(ok)} electrodes have no {TARGET}; they are left out of every split")
    splits = list_splits(cfg, args.splits)
    if args.model in ("analytic", "m0"):
        run_simple(cfg, df, splits, args.model, ok)
    elif args.model in ("m1", "m1b"):
        run_xgb(cfg, df, splits, args.model, ok, args.n_trials, args.rerun)
    else:
        run_gnn(cfg, df, tdf, splits, args.model, ok, args.epochs or cfg["cgcnn"]["epochs"], args.rerun)
    print("Next: python src/capacity_audit.py --report")


if __name__ == "__main__":
    main()

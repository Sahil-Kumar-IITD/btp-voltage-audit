"""PHASE 5 analysis: does encoding both structures help? (RQ4)

Reads results/baselines.csv + results/gnn.csv (latest row per model x split) and the
per-sample predictions, then writes results/phase5_comparison.md with:
  1. Test MAE (V), mean +- s.d. over seeds, per protocol
  2. Skill relative to M0 = 1 - MAE_model / MAE_M0  (same definition as report Eq. 3.1)
  3. Paired t-tests on identical frozen splits (matched by seed): M3 vs M2, M3 vs M1
  4. OOD MAE by withheld element (Mn / Ni / Co), mean +- s.d. over seeds, with skill vs M0
  5. An auto-written one-line answer to RQ4 per protocol

Usage   python src/compare_models.py [--models M0_mean,M1_magpie_xgb,M2_cgcnn,M3_siamese_cgcnn]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, load_config, load_table  # noqa: E402

SCHEMES = ["random", "composition", "ood_mnnico"]
LABEL = {"random": "Random", "composition": "Composition-aware", "ood_mnnico": "OOD (Mn/Ni/Co)"}
DEFAULT = "M0_mean,M1_magpie_xgb,M2_cgcnn,M3_siamese_cgcnn,M3d_siamese_diff"


def load_results(rdir: Path) -> pd.DataFrame:
    frames = [pd.read_csv(rdir / f) for f in ("baselines.csv", "gnn.csv") if (rdir / f).exists()]
    res = pd.concat(frames)
    return res.sort_values("timestamp").drop_duplicates(["model", "split_name"], keep="last")


def ms(x) -> str:
    x = np.asarray(x, dtype=float)
    if len(x) == 0:
        return "—"
    return f"{x.mean():.3f} ± {x.std(ddof=1):.3f}" if len(x) > 1 else f"{x.mean():.3f}"


def paired(res, a, b, scheme):
    ra = res[(res.model == a) & (res.split_scheme == scheme)].set_index("seed")["mae"]
    rb = res[(res.model == b) & (res.split_scheme == scheme)].set_index("seed")["mae"]
    seeds = sorted(set(ra.index) & set(rb.index))
    if len(seeds) < 2:
        return None
    da, db = ra.loc[seeds].to_numpy(), rb.loc[seeds].to_numpy()
    t, p = stats.ttest_rel(da, db)
    return {"n": len(seeds), "diff": float(np.mean(da - db)), "t": float(t), "p": float(p),
            "wins": int(np.sum(da < db))}


def per_element(cfg, df, model, elements, scheme="ood_mnnico"):
    pdir = cfg["paths"]["results_dir"] / "predictions" / model
    files = sorted(pdir.glob(f"{scheme}_s*.csv")) if pdir.exists() else []
    els = df.set_index("battery_id")["elements_discharge"].str.split("|")
    out = {e: [] for e in elements}
    for f in files:
        p = pd.read_csv(f)
        e_of = els.reindex(p["battery_id"]).to_numpy()
        err = np.abs(p["y_pred"] - p["y_true"]).to_numpy()
        for e in elements:
            mask = np.array([isinstance(s, (list, np.ndarray)) and e in s for s in e_of])
            if mask.any():
                out[e].append(float(err[mask].mean()))
    counts = {e: int(df["elements_discharge"].str.split("|").map(lambda s: e in s)
                     .loc[df["contains_ood"]].sum()) for e in elements}
    return out, counts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--models", default=DEFAULT)
    args = ap.parse_args()
    cfg = load_config(args.config)
    rdir = cfg["paths"]["results_dir"]
    res = load_results(rdir)
    models = [m for m in args.models.split(",") if m in set(res.model)]
    if "M3_siamese_cgcnn" not in models:
        sys.exit("No M3_siamese_cgcnn rows in results/gnn.csv - run src/train_siamese.py first.")
    df = load_table(cfg)
    L = ["# Phase 5 — paired-structure model (RQ4)", "",
         "M3 = Siamese CGCNN, one shared encoder on the charged AND discharged structure. "
         "All models use identical frozen splits; mean ± s.d. over seeds.", ""]

    # 1. MAE
    L += ["## 1. Test MAE (V)", "", "| Model | " + " | ".join(LABEL[s] for s in SCHEMES) + " |",
          "|---|" + "---|" * len(SCHEMES)]
    for m in models:
        r = res[res.model == m]
        L.append(f"| {m} | " + " | ".join(ms(r[r.split_scheme == s]["mae"]) for s in SCHEMES) + " |")
    L.append("")

    # 2. Skill vs M0
    if "M0_mean" in models:
        L += ["## 2. Skill relative to M0 (1 − MAE/MAE_M0)", "",
              "| Model | " + " | ".join(LABEL[s] for s in SCHEMES) + " |", "|---|" + "---|" * len(SCHEMES)]
        m0 = res[res.model == "M0_mean"].groupby("split_scheme")["mae"].mean()
        for m in models:
            if m == "M0_mean":
                continue
            mm = res[res.model == m].groupby("split_scheme")["mae"].mean()
            L.append(f"| {m} | " + " | ".join(
                f"{100 * (1 - mm[s] / m0[s]):.0f}%" if s in mm and s in m0 else "—" for s in SCHEMES) + " |")
        L.append("")

    # 3. Paired tests
    L += ["## 3. Paired t-tests on identical splits (two-sided)", "",
          "ΔMAE = MAE(M3) − MAE(other); negative means M3 is better. Wins = seeds where M3 is lower.", "",
          "| Comparison | Protocol | n | ΔMAE (V) | t | p | M3 wins |", "|---|---|---|---|---|---|---|"]
    verdicts = {}
    for other in [m for m in ("M2_cgcnn", "M1_magpie_xgb", "M3d_siamese_diff") if m in models]:
        for s in SCHEMES:
            r = paired(res, "M3_siamese_cgcnn", other, s)
            if r is None:
                continue
            L.append(f"| M3 vs {other} | {LABEL[s]} | {r['n']} | {r['diff']:+.3f} | {r['t']:.2f} | "
                     f"{r['p']:.3g} | {r['wins']}/{r['n']} |")
            if other == "M2_cgcnn":
                verdicts[s] = r
    L.append("")

    # 4. Per-element OOD
    elements = cfg["splits"]["ood_elements"]
    pe = {m: per_element(cfg, df, m, elements) for m in models}
    counts = next(iter(pe.values()))[1]
    L += ["## 4. OOD test MAE by withheld element (V)", "",
          "| Element | Electrodes | " + " | ".join(models) + " |", "|---|---|" + "---|" * len(models)]
    for e in elements:
        L.append(f"| {e} | {counts[e]} | " + " | ".join(ms(pe[m][0][e]) for m in models) + " |")
    if "M0_mean" in models:
        L += ["", "Skill vs M0 per element:", "", "| Element | " + " | ".join(m for m in models if m != "M0_mean") + " |",
              "|---|" + "---|" * (len(models) - 1)]
        for e in elements:
            m0e = np.mean(pe["M0_mean"][0][e]) if pe["M0_mean"][0][e] else np.nan
            L.append(f"| {e} | " + " | ".join(
                f"{100 * (1 - np.mean(pe[m][0][e]) / m0e):+.0f}%" if pe[m][0][e] else "—"
                for m in models if m != "M0_mean") + " |")
    L.append("")

    # 5. RQ4 answer
    L += ["## 5. RQ4 — does encoding both structures help?", ""]
    for s, r in verdicts.items():
        if r["p"] < 0.05:
            word = "improves on" if r["diff"] < 0 else "is worse than"
            L.append(f"- **{LABEL[s]}:** M3 {word} M2 by {abs(r['diff']):.3f} V "
                     f"(paired t = {r['t']:.2f}, p = {r['p']:.3g}, {r['wins']}/{r['n']} seeds).")
        else:
            L.append(f"- **{LABEL[s]}:** no significant difference from M2 "
                     f"(ΔMAE {r['diff']:+.3f} V, p = {r['p']:.2f}, {r['wins']}/{r['n']} seeds).")
    L += ["", "_With n = 5 seeds a paired t-test has low power; report ΔMAE and wins alongside p._", ""]

    out = rdir / "phase5_comparison.md"
    out.write_text("\n".join(L) + "\n")
    print("\n".join(L))
    print(f"Saved -> {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()

"""PHASE 7 - M5: ZERO-SHOT average voltage from MACE-MP-0 energies (no training on voltages at all).

Average intercalation voltage between a charged (Li_x1 H) and a discharged (Li_x2 H) phase of the
same host framework H (Aydinol & Ceder; the same equation the Materials Project uses):

    V = - [ E(Li_x2 H) - E(Li_x1 H) - (x2 - x1) * mu_Li ] / (x2 - x1)          (volts, energies in eV)

E is per host formula unit and mu_Li the energy per atom of Li metal, all from MACE-MP-0.
Composition-based energy corrections (anion, +U) cancel because the host is identical on both sides.

Each electrode gets one prediction; it is then scored on every frozen split's TEST set, so M5 sits in
the same tables as M0-M4. "Training" sets are not used.

Outputs  results/gnn.csv (model M5_mace_zeroshot[_relax]), results/predictions/<model>/*.csv,
         data/features/mace_voltage_<tag>.csv, results/mace_zeroshot.md
Usage    python src/mace_zeroshot.py [--model medium] [--relax]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, list_splits, load_config, load_split, load_table, log_result, metrics, save_predictions, subset  # noqa: E402
from mace_features import load_cache  # noqa: E402


def host_and_x(comp):
    """Composition -> (reduced host formula, Li per host formula unit, host formula units in cell)."""
    from pymatgen.core import Composition
    host = Composition({el: amt for el, amt in comp.items() if el.symbol != "Li"})
    red, k = host.get_reduced_composition_and_factor()
    return red.reduced_formula, comp["Li"] / k, k


def mace_voltages(cfg, df, cache) -> pd.DataFrame:
    from pymatgen.core import Structure
    sdir, mu = cfg["paths"]["structures_dir"], cache["meta"]["mu_li"]
    comps = {}
    for i in set(df["id_charge"]) | set(df["id_discharge"]):
        with open(sdir / f"{i}.json") as f:
            comps[i] = Structure.from_dict(json.load(f)).composition
    rows = []
    for r in df.itertuples():
        v, note = np.nan, ""
        hc, xc, kc = host_and_x(comps[r.id_charge])
        hd, xd, kd = host_and_x(comps[r.id_discharge])
        if r.id_charge not in cache["e"] or r.id_discharge not in cache["e"]:
            note = "missing MACE energy"
        elif hc != hd:
            note = f"host mismatch {hc} vs {hd}"
        elif xd - xc <= 1e-8:
            note = "no Li inserted"
        else:
            ec, ed = cache["e"][r.id_charge] / kc, cache["e"][r.id_discharge] / kd
            v = -((ed - ec) - (xd - xc) * mu) / (xd - xc)
        rows.append({"battery_id": r.battery_id, "v_dft": r.average_voltage, "v_mace": v,
                     "x_charge": xc, "x_discharge": xd, "contains_ood": r.contains_ood,
                     "elements_discharge": r.elements_discharge, "note": note})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--model", default="medium")
    ap.add_argument("--relax", action="store_true")
    args = ap.parse_args()
    cfg = load_config(args.config)
    df = load_table(cfg)
    cache = load_cache(cfg, args.model, args.relax)
    tag = f"{args.model}_{'relax' if args.relax else 'sp'}"
    name = "M5_mace_zeroshot" + ("_relax" if args.relax else "")
    V = mace_voltages(cfg, df, cache)
    vpath = cfg["paths"]["features_dir"] / f"mace_voltage_{tag}.csv"
    V.to_csv(vpath, index=False)
    ok = V["v_mace"].notna()
    print(f"[{name}] {cache['meta']['model']}, mu_Li = {cache['meta']['mu_li']:.4f} eV/atom | "
          f"voltage computed for {ok.sum()}/{len(V)} electrodes")
    if (~ok).any():
        print("  not computed:", V.loc[~ok, "note"].value_counts().to_dict())

    # whole-dataset diagnostics
    err = (V["v_mace"] - V["v_dft"])[ok]
    L = [f"# M5 — zero-shot MACE voltage ({cache['meta']['model']}, {'relaxed' if args.relax else 'single-point'})", "",
         f"mu_Li = {cache['meta']['mu_li']:.4f} eV/atom. Computed for {ok.sum()} / {len(V)} electrodes.", "",
         "| Subset | n | MAE (V) | mean signed error (V) | RMSE (V) |", "|---|---|---|---|---|"]
    subsets = {"All": ok, "Without Mn/Ni/Co": ok & ~V["contains_ood"], "With Mn/Ni/Co": ok & V["contains_ood"]}
    for e in cfg["splits"]["ood_elements"]:
        subsets[f"Contains {e}"] = ok & V["elements_discharge"].str.split("|").map(lambda s, e=e: e in s)
    for lab, m in subsets.items():
        d = (V["v_mace"] - V["v_dft"])[m]
        if len(d):
            L.append(f"| {lab} | {len(d)} | {d.abs().mean():.3f} | {d.mean():+.3f} | {np.sqrt((d ** 2).mean()):.3f} |")
    L += ["", "Mean signed error > 0 means MACE over-predicts the DFT voltage.",
          "Caveat: MACE-MP-0 was trained on MPtrj; these structures are likely in its training data.", ""]

    for sname in list_splits(cfg, "all"):
        split = load_split(cfg, sname, df)
        te = subset(V.rename(columns={"v_dft": "average_voltage"}), split["test"])
        m_ok = te["v_mace"].notna()
        pred = te["v_mace"].copy()
        if not m_ok.all():
            # fall back to the TRAIN mean (an honest, non-leaking default) for the few uncomputable rows
            pred = pred.fillna(subset(df, split["train"])["average_voltage"].mean())
        m = metrics(te["average_voltage"], pred)
        log_result(cfg, "gnn.csv", name, split, m,
                   notes=f"zero-shot;{cache['meta']['model']};n_fallback={int((~m_ok).sum())}")
        save_predictions(cfg, name, split, te["battery_id"], te["average_voltage"].to_numpy(), pred.to_numpy())
    out = cfg["paths"]["results_dir"] / "mace_zeroshot.md"
    out.write_text("\n".join(L) + "\n")
    print("\n".join(L))
    print(f"Saved -> {vpath.relative_to(ROOT)}, {out.relative_to(ROOT)}")
    print("Next: python src/train_mace_head.py --splits all   (M4)  and  --delta  (M4d)")


if __name__ == "__main__":
    main()

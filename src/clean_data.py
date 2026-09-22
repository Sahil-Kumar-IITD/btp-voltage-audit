"""PHASE 1 - Steps 1.2 and 1.4: raw JSON -> one clean table. Every dropped row is logged.

Outputs
  data/li_electrodes.parquet      the single table every later script reads
  results/cleaning_log.csv        rule-by-rule deletion counts  (goes verbatim in thesis methods)

Usage
  python src/clean_data.py
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd
from pymatgen.core import Composition, Structure

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, load_config  # noqa: E402


def comp_info(formula: str) -> tuple[str, str, str]:
    c = Composition(formula)
    return c.reduced_formula, c.anonymized_formula, "|".join(sorted(e.symbol for e in c.elements))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--no-structures", action="store_true",
                    help="build the table without structure files (composition-only work: M0/M1). "
                         "Re-run WITHOUT this flag once structures are downloaded, before Phase 4.")
    args = ap.parse_args()
    cfg = load_config(args.config)
    raw = cfg["paths"]["raw_dir"] / "electrodes.json"
    sdir = cfg["paths"]["structures_dir"]
    with open(raw) as f:
        df = pd.DataFrame(json.load(f))

    log = [("Raw Li insertion electrodes from MP", len(df), 0)]

    if "battery_id" not in df or df["battery_id"].isna().all():
        # some cached/older responses omit it; a (charged, discharged) pair uniquely defines an electrode
        df["battery_id"] = df["id_charge"].astype(str) + "__" + df["id_discharge"].astype(str)
        print("  note: battery_id absent in raw data -> built as '<id_charge>__<id_discharge>'")

    def drop(mask, rule):
        nonlocal df
        n = int(mask.sum())
        df = df[~mask].copy()
        log.append((rule, len(df), n))

    required = ["battery_id", "average_voltage", "formula_charge", "formula_discharge",
                "id_charge", "id_discharge"]
    drop(df[required].isna().any(axis=1), "Missing voltage, formula or material id")

    vmin, vmax = cfg["data"]["voltage_min"], cfg["data"]["voltage_max"]
    df["average_voltage"] = df["average_voltage"].astype(float)
    drop((df["average_voltage"] < vmin) | (df["average_voltage"] > vmax),
         f"Average voltage outside [{vmin}, {vmax}] V")

    df["id_charge"] = df["id_charge"].astype(str)
    df["id_discharge"] = df["id_discharge"].astype(str)
    if not args.no_structures:
        has = lambda i: (sdir / f"{i}.json").exists()  # noqa: E731
        drop(~(df["id_charge"].map(has) & df["id_discharge"].map(has)),
             "Charged or discharged structure unavailable")

    drop(df["id_charge"] == df["id_discharge"], "Charged and discharged are the same material")

    df = df.sort_values("battery_id")
    drop(df.duplicated(subset=["id_charge", "id_discharge"], keep="first"),
         "Duplicate (charged, discharged) structure pair")

    # ---- derived columns used by splits, baselines and EDA
    for side in ("charge", "discharge"):
        info = df[f"formula_{side}"].map(comp_info)
        df[f"reduced_formula_{side}"] = info.map(lambda t: t[0])
        df[f"anonymous_formula_{side}"] = info.map(lambda t: t[1])
        df[f"elements_{side}"] = info.map(lambda t: t[2])

    def natoms(mp_id):
        with open(sdir / f"{mp_id}.json") as f:
            return len(Structure.from_dict(json.load(f)))
    if args.no_structures:
        df["n_atoms_charge"] = float("nan")
        df["n_atoms_discharge"] = float("nan")
    else:
        df["n_atoms_charge"] = df["id_charge"].map(natoms)
        df["n_atoms_discharge"] = df["id_discharge"].map(natoms)

    ood = set(cfg["splits"]["ood_elements"])
    df["contains_ood"] = df["elements_discharge"].map(lambda s: bool(ood & set(s.split("|"))))

    keep = ["battery_id", "average_voltage", "capacity_grav", "capacity_vol", "num_steps",
            "max_delta_volume", "stability_charge", "stability_discharge",
            "id_charge", "id_discharge", "formula_charge", "formula_discharge",
            "reduced_formula_charge", "reduced_formula_discharge",
            "anonymous_formula_charge", "anonymous_formula_discharge",
            "elements_charge", "elements_discharge", "n_atoms_charge", "n_atoms_discharge",
            "contains_ood"]
    df = df[[c for c in keep if c in df.columns]].reset_index(drop=True)
    for c in ("capacity_grav", "capacity_vol", "max_delta_volume", "stability_charge",
              "stability_discharge"):
        if c in df:
            df[c] = pd.to_numeric(df[c], errors="coerce")

    out = cfg["paths"]["table"]
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)

    logdf = pd.DataFrame(log, columns=["step", "rows_remaining", "rows_removed"])
    rdir = cfg["paths"]["results_dir"]
    rdir.mkdir(parents=True, exist_ok=True)
    logdf.to_csv(rdir / "cleaning_log.csv", index=False)

    print("\nCLEANING LOG  (copy into thesis methods)")
    print(logdf.to_string(index=False))
    print(f"\nFinal N = {len(df)}   |   containing {'/'.join(sorted(ood))}: "
          f"{int(df['contains_ood'].sum())}   |   saved -> {out.relative_to(ROOT)}")
    need = sum(cfg["splits"][k] for k in ("n_train", "n_val", "n_test"))
    if len(df) < need:
        print(f"WARNING: N={len(df)} < {need} required by the split sizes in the config.")
    print("Next: python src/eda.py")


if __name__ == "__main__":
    main()

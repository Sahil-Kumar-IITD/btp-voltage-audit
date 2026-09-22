"""PHASE 2 - Steps 2.1, 2.2, 2.3: build, freeze and audit the splits. Run ONCE.

Three schemes x 5 seeds = 15 frozen JSON files:
  random_s{seed}        plain shuffle, n_train / n_val / n_test
  composition_s{seed}   whole composition groups kept on one side (leakage-controlled)
  ood_mnnico_s{seed}    test = EVERY electrode containing Mn, Ni or Co;
                        train/val drawn only from the rest (val is in-distribution, so
                        early stopping and tuning never see the OOD chemistries)

Train size is matched (n_train) across all schemes, so differences in test error come
from the split protocol, not from training-set size.

Paired-target grouping ('pair_union', default): average voltage depends on TWO structures.
Electrodes are linked if they share a reduced formula on EITHER side (charged or
discharged); connected components form the groups. This stops a charged framework
from leaking through a different electrode that shares it.

Outputs
  splits/*.json                   frozen, read-only
  results/leakage_report.csv      Step 2.3 - evidence for the leakage claim (thesis figure)

Usage
  python src/make_splits.py            # refuses to overwrite existing splits
  python src/make_splits.py --force    # only if you have NOT yet reported results on them
"""
from __future__ import annotations

import argparse
import json
import os
import stat
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, load_config, load_table, table_fingerprint  # noqa: E402


# --------------------------------------------------------------------------- grouping
def group_labels(df: pd.DataFrame, key: str) -> np.ndarray:
    if key == "discharge_formula":
        return df["reduced_formula_discharge"].to_numpy()
    if key == "prototype":
        return df["anonymous_formula_discharge"].to_numpy()
    if key != "pair_union":
        raise ValueError(f"unknown composition_group_key: {key}")
    # union-find over formulas; each electrode joins its charged and discharged formulas
    parent: dict[str, str] = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)

    for c, d in zip(df["reduced_formula_charge"], df["reduced_formula_discharge"]):
        union(c, d)  # a formula is a formula, whichever side it appears on
    return np.array([find(d) for d in df["reduced_formula_discharge"]])


# --------------------------------------------------------------------------- split builders
def sizes(cfg, n_available):
    nt, nv, ne = (cfg["splits"][k] for k in ("n_train", "n_val", "n_test"))
    total = nt + nv + ne
    if n_available < total:
        f = n_available / total
        nt, nv, ne = int(nt * f), int(nv * f), int(ne * f)
        print(f"  WARNING: only {n_available} rows; scaling split sizes to {nt}/{nv}/{ne}")
    return nt, nv, ne


def random_split(df, cfg, seed):
    nt, nv, ne = sizes(cfg, len(df))
    idx = np.random.default_rng(seed).permutation(len(df))
    return idx[ne + nv:ne + nv + nt], idx[ne:ne + nv], idx[:ne]


def composition_split(df, cfg, seed, key):
    nt, nv, ne = sizes(cfg, len(df))
    labels = group_labels(df, key)
    groups = pd.Series(np.arange(len(df))).groupby(labels).apply(list).to_dict()
    names = sorted(groups)
    rng = np.random.default_rng(seed)
    rng.shuffle(names)
    # oversized groups can never go to val/test (they would swamp it) -> train pool only
    big = [g for g in names if len(groups[g]) > ne / 2]
    small = [g for g in names if len(groups[g]) <= ne / 2]
    test, val, train = [], [], []
    for g in small:
        members = groups[g]
        if len(test) < ne:
            test += members
        elif len(val) < nv:
            val += members
        else:
            train += members
    train_pool = train + [i for g in big for i in groups[g]]
    train_pool = list(rng.permutation(train_pool))
    info = {"n_groups": len(names), "n_oversized_groups_forced_to_train": len(big),
            "largest_group": max(len(v) for v in groups.values())}
    return np.array(train_pool[:nt]), np.array(val), np.array(test), info


def ood_split(df, cfg, seed):
    nt, nv, _ = (cfg["splits"][k] for k in ("n_train", "n_val", "n_test"))
    is_ood = df["contains_ood"].to_numpy()
    test = np.where(is_ood)[0]
    rest = np.random.default_rng(seed).permutation(np.where(~is_ood)[0])
    if len(rest) < nt + nv:
        f = len(rest) / (nt + nv)
        nt, nv = int(nt * f), int(nv * f)
        print(f"  WARNING: only {len(rest)} non-OOD rows; using train/val = {nt}/{nv}")
    return rest[nv:nv + nt], rest[:nv], test


# --------------------------------------------------------------------------- leakage audit
def leakage(df, tr, te):
    def col(c, idx):
        return df[c].to_numpy()[idx]
    tr_d = set(col("reduced_formula_discharge", tr))
    tr_any = tr_d | set(col("reduced_formula_charge", tr))
    tr_proto = set(col("anonymous_formula_discharge", tr))
    te_d = col("reduced_formula_discharge", te)
    te_c = col("reduced_formula_charge", te)
    te_p = col("anonymous_formula_discharge", te)
    return {
        "frac_test_discharge_formula_in_train": float(np.mean([f in tr_d for f in te_d])),
        "frac_test_either_side_formula_in_train": float(np.mean(
            [(d in tr_any) or (c in tr_any) for d, c in zip(te_d, te_c)])),
        "frac_test_prototype_in_train": float(np.mean([p in tr_proto for p in te_p])),
    }


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    cfg = load_config(args.config)
    df = load_table(cfg)
    sdir = cfg["paths"]["splits_dir"]
    sdir.mkdir(parents=True, exist_ok=True)
    existing = list(sdir.glob("*.json"))
    if existing and not args.force:
        sys.exit(f"{len(existing)} frozen splits already exist in {sdir}. Splits are made once. "
                 f"Use --force only if no results have been reported on them yet.")
    for p in existing:
        os.chmod(p, stat.S_IWUSR | stat.S_IRUSR)
        p.unlink()

    # Train size must be identical across schemes. If the non-OOD pool is too small for
    # n_train + n_val, shrink train/val for EVERY scheme by the same factor.
    nt, nv = cfg["splits"]["n_train"], cfg["splits"]["n_val"]
    n_rest = int((~df["contains_ood"]).sum())
    if n_rest < nt + nv:
        f = n_rest / (nt + nv)
        cfg["splits"]["n_train"], cfg["splits"]["n_val"] = int(nt * f), int(nv * f)
        print(f"NOTE: only {n_rest} non-{'/'.join(cfg['splits']['ood_elements'])} electrodes. "
              f"To keep train size matched across schemes, ALL schemes use "
              f"train/val = {cfg['splits']['n_train']}/{cfg['splits']['n_val']} "
              f"(config asked {nt}/{nv}). Report this in the thesis.")

    fp = table_fingerprint(df)
    key = cfg["splits"]["composition_group_key"]
    ids = df["battery_id"].to_numpy()
    rows = []
    for seed in cfg["splits"]["seeds"]:
        built = {
            "random": (*random_split(df, cfg, seed), {}),
            "composition": composition_split(df, cfg, seed, key),
            "ood_mnnico": (*ood_split(df, cfg, seed), {}),
        }
        for scheme, (tr, va, te, info) in built.items():
            assert not (set(tr) & set(va) or set(tr) & set(te) or set(va) & set(te)), scheme
            name = f"{scheme}_s{seed}"
            split = {
                "name": name, "scheme": scheme, "seed": seed,
                "train": ids[tr].tolist(), "val": ids[va].tolist(), "test": ids[te].tolist(),
                "meta": {"table_fingerprint": fp, "config": cfg["_config_file"],
                         "group_key": key if scheme == "composition" else None,
                         "ood_elements": cfg["splits"]["ood_elements"] if scheme == "ood_mnnico" else None,
                         **info},
            }
            path = sdir / f"{name}.json"
            with open(path, "w") as f:
                json.dump(split, f, indent=1)
            os.chmod(path, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)  # read-only
            rows.append({"split_name": name, "scheme": scheme, "seed": seed,
                         "n_train": len(tr), "n_val": len(va), "n_test": len(te),
                         **leakage(df, tr, te), **{k: v for k, v in info.items()}})

    rep = pd.DataFrame(rows)
    rdir = cfg["paths"]["results_dir"]
    rdir.mkdir(parents=True, exist_ok=True)
    rep.to_csv(rdir / "leakage_report.csv", index=False)
    cols = ["n_train", "n_val", "n_test", "frac_test_discharge_formula_in_train",
            "frac_test_either_side_formula_in_train", "frac_test_prototype_in_train"]
    summ = rep.groupby("scheme")[cols].mean().round(3)
    print(f"\n{len(rows)} splits frozen (read-only) -> {sdir.relative_to(ROOT)}/")
    print(f"composition grouping key: {key}")
    print("\nLEAKAGE AUDIT (mean over seeds) - Checkpoint 2")
    print(summ.to_string())
    comp_leak = summ.loc["composition", "frac_test_either_side_formula_in_train"]
    if comp_leak > 0:
        print(f"\nWARNING: composition splits still share formulas with train ({comp_leak}). "
              f"Should be 0 with pair_union.")
    print("\nNext: python src/baseline_mean.py")


if __name__ == "__main__":
    main()

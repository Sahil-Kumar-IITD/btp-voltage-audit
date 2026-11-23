"""PHASE 8 - Step 8.1: deep ensembles for uncertainty quantification (Gap 5).

A deep ensemble = K copies of the same model trained on the SAME frozen split with different random
seeds (initialisation + mini-batch order). The spread of their predictions is the uncertainty.

  --model m3b   M3b Siamese CGCNN with physical atom features (best trained GNN, no pretraining leakage)
                member 0 = the M3b model already trained in Phase 6 (its checkpoint is reloaded, not
                retrained); members 1..K-1 are new seeds.  ~80 s per member per split on a T4.
  --model m4d   MACE-MP-0 zero-shot + learned correction (heads train in seconds).

Every member predicts BOTH the validation set (used only to recalibrate the uncertainty) and the test
set. Nothing else changes: same splits, hyperparameters, early stopping and test-once protocol.

Resumable: finished members are skipped; an interrupted member resumes from its 5-epoch checkpoint.

Outputs  results/ensembles/<model>/<split>/member<k>.csv   (battery_id, part, y_true, y_pred)
Usage    python src/train_ensemble.py --model m3b --members 5 --splits random
         python src/train_ensemble.py --model m3b --members 5 --splits ood_mnnico
         python src/train_ensemble.py --model m4d --members 5 --splits all
then     python src/uq_analysis.py
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_graphs import graph_path  # noqa: E402
from common import list_splits, load_config, load_split, load_table, subset  # noqa: E402

SEED_STRIDE = 1000           # member k uses seed = split_seed + k * SEED_STRIDE
NAMES = {"m3b": "M3b_siamese_phys", "m4d": "M4d_mace_delta"}


def save_member(path: Path, va, te, pva, pte):
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.concat([
        pd.DataFrame({"battery_id": va["battery_id"], "part": "val", "y_true": va["average_voltage"], "y_pred": pva}),
        pd.DataFrame({"battery_id": te["battery_id"], "part": "test", "y_true": te["average_voltage"], "y_pred": pte}),
    ]).to_csv(path, index=False)


# --------------------------------------------------------------------------- M3b members
def run_m3b(cfg, df, splits, K, epochs, dev, out_root):
    from physical import build_atom_table
    from train_physical import loader, make_model, predict, train_one
    graphs = torch.load(graph_path(cfg))
    table = build_atom_table(cfg)
    ck_dir = cfg["paths"]["results_dir"] / "checkpoints" / NAMES["m3b"]
    for sname in splits:
        split = load_split(cfg, sname, df)
        tr, va, te = (subset(df, split[k]) for k in ("train", "val", "test"))
        for k in range(K):
            out = out_root / sname / f"member{k}.csv"
            if out.exists():
                continue
            seed = split["seed"] + k * SEED_STRIDE
            ck = ck_dir / f"{sname}.pt"
            if k == 0 and ck.exists():
                c = torch.load(ck, map_location=dev, weights_only=False)
                model = make_model(cfg, table, True).to(dev)
                model.load_state_dict(c["state_dict"])
                mu, sd = c["y_mean"], c["y_std"]
                how = "reused Phase 6 checkpoint"
            else:
                resume = cfg["paths"]["results_dir"] / "checkpoints" / "ensemble_m3b" / f"{sname}_m{k}_RESUME.pt"
                model, (mu, sd), _, best = train_one(cfg, table, True, tr, va, graphs, seed, epochs,
                                                      cfg["cgcnn"]["patience"], dev, log_every=1000,
                                                      resume_path=resume)
                how = f"trained, seed {seed}, best epoch {best}"
            pva = predict(model, loader(va, graphs, mu, sd, True), dev, mu, sd)
            pte = predict(model, loader(te, graphs, mu, sd, True), dev, mu, sd)
            save_member(out, va, te, pva, pte)
            print(f"  {sname} member {k}: test MAE {np.mean(np.abs(pte - te['average_voltage'].to_numpy())):.4f} V ({how})")


# --------------------------------------------------------------------------- M4d members
def run_m4d(cfg, df, splits, K, dev, out_root, mace_model="medium"):
    from mace_features import load_cache
    from train_mace_head import features, fit
    cache = load_cache(cfg, mace_model, False)
    vm = pd.read_csv(cfg["paths"]["features_dir"] / f"mace_voltage_{mace_model}_sp.csv").set_index("battery_id")["v_mace"]
    for sname in splits:
        split = load_split(cfg, sname, df)
        tr, va, te = (subset(df, split[k]) for k in ("train", "val", "test"))
        X = {"tr": features(tr, cache), "va": features(va, cache), "te": features(te, cache)}
        mu, sd = X["tr"].mean(0), X["tr"].std(0) + 1e-6
        X = {k: (v - mu) / sd for k, v in X.items()}
        fill = float(tr["average_voltage"].mean())
        base = {k: np.nan_to_num(vm.reindex(r["battery_id"]).to_numpy(), nan=fill)
                for k, r in (("tr", tr), ("va", va), ("te", te))}
        ytr = tr["average_voltage"].to_numpy() - base["tr"]
        yva = va["average_voltage"].to_numpy() - base["va"]
        ym, ys = ytr.mean(), ytr.std() + 1e-9
        for k in range(K):
            out = out_root / sname / f"member{k}.csv"
            if out.exists():
                continue
            model, _ = fit(cfg, X["tr"], (ytr - ym) / ys, X["va"], (yva - ym) / ys, split["seed"] + k * SEED_STRIDE, dev)
            with torch.no_grad():
                p = {s: model(torch.tensor(X[s], device=dev)).cpu().numpy() * ys + ym + base[s] for s in ("va", "te")}
            save_member(out, va, te, p["va"], p["te"])
        print(f"  {sname}: {K} members done")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--model", choices=sorted(NAMES), default="m3b")
    ap.add_argument("--members", type=int, default=5)
    ap.add_argument("--splits", default="random")
    ap.add_argument("--epochs", type=int, default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    df = load_table(cfg)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_root = cfg["paths"]["results_dir"] / "ensembles" / NAMES[args.model]
    splits = list_splits(cfg, args.splits)
    print(f"[8.1] ensemble {NAMES[args.model]} x {args.members} members | {len(splits)} splits | device={dev}")
    if args.model == "m3b":
        run_m3b(cfg, df, splits, args.members, args.epochs or cfg["cgcnn"]["epochs"], dev, out_root)
    else:
        run_m4d(cfg, df, splits, args.members, dev, out_root)
    print("Next: python src/uq_analysis.py")


if __name__ == "__main__":
    main()

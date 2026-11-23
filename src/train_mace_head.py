"""PHASE 7 - M4 / M4d: frozen MACE-MP-0 descriptors + a small trained regression head.

Transfer learning: the foundation model is NOT fine-tuned. Each structure is represented by its
mean-pooled MACE invariant descriptors (src/mace_features.py). Each electrode becomes the same
paired input M3 uses:   x = [ d_discharged , d_charged , d_discharged - d_charged ]   (3 x 256)

  M4   head predicts the DFT voltage directly
  M4d  (--delta) head predicts the CORRECTION  V_DFT - V_MACE(zero-shot), and the model outputs
       V_MACE + correction  (Delta-learning: physics baseline + learned residual)

Protocol identical to M2/M3: same frozen splits and seeds, inputs and targets standardised with TRAIN
statistics only, AdamW, L1 loss, early stopping on VAL MAE (patience from config), test touched once.
Trains in seconds per split (GPU or CPU).

Usage   python src/train_mace_head.py --splits all            # M4
        python src/train_mace_head.py --splits all --delta    # M4d (run mace_zeroshot.py first)
"""
from __future__ import annotations

import argparse
import copy
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import list_splits, load_config, load_split, load_table, log_result, metrics, save_predictions, set_seed, subset  # noqa: E402
from mace_features import load_cache  # noqa: E402
from train_siamese import already_done, db_version  # noqa: E402


def features(df, cache) -> np.ndarray:
    D = cache["desc"]
    dd = torch.stack([D[i] for i in df["id_discharge"]]).numpy()
    dc = torch.stack([D[i] for i in df["id_charge"]]).numpy()
    return np.concatenate([dd, dc, dd - dc], axis=1).astype(np.float32)


class Head(nn.Module):
    def __init__(self, d_in, h=256):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_in, h), nn.SiLU(), nn.Linear(h, 64), nn.SiLU(), nn.Linear(64, 1))

    def forward(self, x):
        return self.net(x).squeeze(-1)


def fit(cfg, Xtr, ytr, Xva, yva, seed, dev, max_epochs=None):
    c = cfg["cgcnn"]
    set_seed(seed)
    model = Head(Xtr.shape[1]).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=c["lr"], weight_decay=c["weight_decay"])
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=15, min_lr=1e-5)
    loss_fn = nn.L1Loss() if c["loss"] == "l1" else nn.MSELoss()
    Xtr_t, ytr_t = torch.tensor(Xtr, device=dev), torch.tensor(ytr, dtype=torch.float32, device=dev)
    Xva_t = torch.tensor(Xva, device=dev)
    gen = torch.Generator().manual_seed(seed)
    best, best_state, best_ep = np.inf, None, 0
    for ep in range(1, (max_epochs or c["epochs"]) + 1):
        model.train()
        for idx in torch.randperm(len(Xtr_t), generator=gen).split(c["batch_size"]):
            idx = idx.to(dev)
            loss = loss_fn(model(Xtr_t[idx]), ytr_t[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            val = float(np.mean(np.abs(model(Xva_t).cpu().numpy() - yva)))
        sched.step(val)
        if val < best:
            best, best_state, best_ep = val, copy.deepcopy(model.state_dict()), ep
        if ep - best_ep >= c["patience"]:
            break
    model.load_state_dict(best_state)
    return model, best_ep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--splits", default="all")
    ap.add_argument("--model", default="medium")
    ap.add_argument("--relax", action="store_true")
    ap.add_argument("--delta", action="store_true", help="M4d: learn V_DFT - V_MACE")
    ap.add_argument("--rerun", action="store_true")
    args = ap.parse_args()
    cfg = load_config(args.config)
    df = load_table(cfg)
    cache = load_cache(cfg, args.model, args.relax)
    tag = f"{args.model}_{'relax' if args.relax else 'sp'}"
    name = ("M4d_mace_delta" if args.delta else "M4_mace_head") + ("_relax" if args.relax else "")
    if args.delta:
        vpath = cfg["paths"]["features_dir"] / f"mace_voltage_{tag}.csv"
        if not vpath.exists():
            sys.exit(f"{vpath} missing - run src/mace_zeroshot.py first")
        vm = pd.read_csv(vpath).set_index("battery_id")["v_mace"]
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[{name}] {cache['meta']['model']} descriptors, device={dev}, MP database {db_version(cfg)}")
    done = set() if args.rerun else already_done(cfg, name)
    for sname in list_splits(cfg, args.splits):
        if sname in done:
            print(f"  {sname}: already logged, skipping")
            continue
        split = load_split(cfg, sname, df)
        tr, va, te = (subset(df, split[k]) for k in ("train", "val", "test"))
        Xtr, Xva, Xte = features(tr, cache), features(va, cache), features(te, cache)
        mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
        Xtr, Xva, Xte = (Xtr - mu) / sd, (Xva - mu) / sd, (Xte - mu) / sd
        base = {k: (vm.reindex(r["battery_id"]).to_numpy() if args.delta else np.zeros(len(r)))
                for k, r in (("tr", tr), ("va", va), ("te", te))}
        if args.delta:
            # electrodes without a MACE voltage fall back to the TRAIN mean as their baseline
            fill = float(tr["average_voltage"].mean())
            base = {k: np.where(np.isnan(v), fill, v) for k, v in base.items()}
        ytr = tr["average_voltage"].to_numpy() - base["tr"]
        yva = va["average_voltage"].to_numpy() - base["va"]
        ym, ys = ytr.mean(), ytr.std() + 1e-9
        model, best_ep = fit(cfg, Xtr, (ytr - ym) / ys, Xva, (yva - ym) / ys, split["seed"], dev)
        with torch.no_grad():
            pred = model(torch.tensor(Xte, device=dev)).cpu().numpy() * ys + ym + base["te"]
        m = metrics(te["average_voltage"], pred)
        log_result(cfg, "gnn.csv", name, split, m,
                   notes=f"best_epoch={best_ep};{cache['meta']['model']};{'delta' if args.delta else 'direct'}")
        save_predictions(cfg, name, split, te["battery_id"], te["average_voltage"].to_numpy(), pred)
    print("\nNext: python src/compare_models.py")


if __name__ == "__main__":
    main()

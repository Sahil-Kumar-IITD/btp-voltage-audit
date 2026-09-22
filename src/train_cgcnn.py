"""PHASE 4 - Steps 4.2, 4.3, 4.4: train M2 = CGCNN on the DISCHARGED structure only.

ALWAYS run the overfit test first (Step 4.4):
    python src/train_cgcnn.py --overfit 50
It trains on 50 samples and evaluates on the SAME 50. Train MAE must fall close to 0.
If it doesn't, the pipeline is broken (graphs, targets, batching) - not the model.

Then:
    python src/train_cgcnn.py --splits random_s42     # one run, check it lands ~0.3 V
    python src/train_cgcnn.py --splits random         # all 5 random seeds  (Step 4.3)
    python src/train_cgcnn.py --splits all            # all 15 splits (needed in Phase 6)

Interrupted (Colab disconnect, laptop sleep)? Rerun the SAME command: it resumes from the
last 5-epoch checkpoint (results/checkpoints/M2_cgcnn/<split>_RESUME.pt).

Protocol: targets standardised with TRAIN mean/std; early stopping on VAL MAE; the TEST set
is evaluated exactly once, with the best-val checkpoint.

Outputs  results/gnn.csv, results/predictions/M2_cgcnn/*.csv,
         results/histories/M2_cgcnn/*.csv, results/checkpoints/M2_cgcnn/*.pt
"""
from __future__ import annotations

import argparse
import copy
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_graphs import graph_path  # noqa: E402
from cgcnn import CGCNNRegressor, ElectrodeDataset, collate  # noqa: E402
from common import ROOT, list_splits, load_config, load_split, load_table, log_result, metrics, save_predictions, set_seed, subset  # noqa: E402

MODEL = "M2_cgcnn"


def device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def make_model(cfg):
    c = cfg["cgcnn"]
    return CGCNNRegressor(c["atom_fea_len"], c["n_conv"], c["h_fea_len"], c["n_gaussians"],
                          cfg["graph"]["cutoff"])


@torch.no_grad()
def predict(model, loader, dev, y_mean, y_std):
    model.eval()
    out = []
    for g, _ in loader:
        out.append(model(g.to(dev)).cpu())
    return torch.cat(out).numpy() * y_std + y_mean


def train_one(cfg, tr_rows, va_rows, graphs, seed, epochs, patience, dev, log_every=10,
              resume_path=None):
    c = cfg["cgcnn"]
    set_seed(seed)
    y_mean, y_std = float(tr_rows["average_voltage"].mean()), float(tr_rows["average_voltage"].std())
    ds_tr = ElectrodeDataset(tr_rows, graphs, "discharge", y_mean, y_std)
    ds_va = ElectrodeDataset(va_rows, graphs, "discharge", y_mean, y_std)
    gen = torch.Generator().manual_seed(seed)
    dl_tr = torch.utils.data.DataLoader(ds_tr, batch_size=c["batch_size"], shuffle=True,
                                        collate_fn=collate, generator=gen, drop_last=len(ds_tr) > c["batch_size"])
    dl_va = torch.utils.data.DataLoader(ds_va, batch_size=256, collate_fn=collate)

    model = make_model(cfg).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=c["lr"], weight_decay=c["weight_decay"])
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=15, min_lr=1e-5)
    loss_fn = torch.nn.L1Loss() if c["loss"] == "l1" else torch.nn.MSELoss()
    y_va = va_rows["average_voltage"].to_numpy()

    best, best_state, best_epoch, hist, start = np.inf, None, 0, [], 1
    if resume_path is not None and resume_path.exists():
        ck = torch.load(resume_path, weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        best, best_state, best_epoch, hist = ck["best"], ck["best_state"], ck["best_epoch"], ck["hist"]
        start = ck["epoch"] + 1
        torch.set_rng_state(ck["torch_rng"]); gen.set_state(ck["gen_rng"])
        print(f"    RESUMED from epoch {ck['epoch']} (best val MAE {best:.4f} V @ {best_epoch})")
    t0 = time.time()
    for ep in range(start, epochs + 1):
        model.train()
        tot, n = 0.0, 0
        for g, y in dl_tr:
            g, y = g.to(dev), y.to(dev)
            loss = loss_fn(model(g), y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item() * len(y)
            n += len(y)
        val_mae = float(np.mean(np.abs(predict(model, dl_va, dev, y_mean, y_std) - y_va)))
        sched.step(val_mae)
        hist.append({"epoch": ep, "train_loss_std_units": tot / n, "val_mae_V": val_mae,
                     "lr": opt.param_groups[0]["lr"]})
        if val_mae < best:
            best, best_state, best_epoch = val_mae, copy.deepcopy(model.state_dict()), ep
        if resume_path is not None and ep % 5 == 0:   # survive disconnects (Colab, laptop sleep)
            resume_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                        "best": best, "best_state": best_state, "best_epoch": best_epoch, "hist": hist,
                        "epoch": ep, "torch_rng": torch.get_rng_state(), "gen_rng": gen.get_state()},
                       resume_path)
        if ep % log_every == 0 or ep == 1:
            print(f"    ep {ep:4d} | train loss {tot / n:.4f} | val MAE {val_mae:.4f} V | "
                  f"best {best:.4f} @ {best_epoch} | {time.time() - t0:.0f}s")
        if ep - best_epoch >= patience:
            print(f"    early stop at epoch {ep} (best val MAE {best:.4f} V @ epoch {best_epoch})")
            break
    model.load_state_dict(best_state)
    if resume_path is not None and resume_path.exists():
        resume_path.unlink()   # run finished; the final checkpoint is saved separately
    return model, (y_mean, y_std), pd.DataFrame(hist), best_epoch


def overfit_test(cfg, df, graphs, n, dev):
    """Step 4.4. Train and evaluate on the same n samples; loss must collapse."""
    split = load_split(cfg, list_splits(cfg, "random")[0], df)
    rows = subset(df, split["train"][:n])
    print(f"[4.4] OVERFIT TEST on {n} training samples (train = eval set, no early stopping)")
    ocfg = copy.deepcopy(cfg)
    ocfg["cgcnn"]["batch_size"] = min(16, n)
    epochs = 400
    model, (mu, sd), _, _ = train_one(ocfg, rows, rows, graphs, 0, epochs, epochs + 1, dev, log_every=50)
    ds = ElectrodeDataset(rows, graphs, "discharge", mu, sd)
    pred = predict(model, torch.utils.data.DataLoader(ds, batch_size=256, collate_fn=collate), dev, mu, sd)
    mae = float(np.mean(np.abs(pred - rows["average_voltage"].to_numpy())))
    thr = 0.1 * rows["average_voltage"].std()
    verdict = "PASS" if mae < thr else "FAIL"
    print(f"\n  train MAE after {epochs} epochs: {mae:.4f} V   (threshold {thr:.4f} V = 10% of target std)")
    print(f"  {verdict}" + ("  -> pipeline can fit data. Proceed to real runs." if verdict == "PASS"
                            else "  -> something is broken: check graphs, target alignment, batching."))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--splits", default="random_s42")
    ap.add_argument("--overfit", type=int, default=0, help="run the Step 4.4 overfit test on N samples")
    ap.add_argument("--epochs", type=int, default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    df = load_table(cfg)
    gp = graph_path(cfg)
    if not gp.exists():
        sys.exit(f"{gp} missing - run src/build_graphs.py first")
    graphs = torch.load(gp)
    dev = device()
    print(f"[{MODEL}] device={dev}, {len(graphs)} graphs loaded")

    if args.overfit:
        overfit_test(cfg, df, graphs, args.overfit, dev)
        return

    epochs = args.epochs or cfg["cgcnn"]["epochs"]
    rdir = cfg["paths"]["results_dir"]
    for name in list_splits(cfg, args.splits):
        split = load_split(cfg, name, df)
        print(f"\n== {name}  (train {len(split['train'])} / val {len(split['val'])} / "
              f"test {len(split['test'])}) ==")
        tr, va, te = (subset(df, split[k]) for k in ("train", "val", "test"))
        resume = rdir / "checkpoints" / MODEL / f"{name}_RESUME.pt"
        model, (mu, sd), hist, best_ep = train_one(cfg, tr, va, graphs, split["seed"], epochs,
                                                   cfg["cgcnn"]["patience"], dev, resume_path=resume)
        ds_te = ElectrodeDataset(te, graphs, "discharge", mu, sd)
        pred = predict(model, torch.utils.data.DataLoader(ds_te, batch_size=256, collate_fn=collate), dev, mu, sd)
        m = metrics(te["average_voltage"], pred)
        log_result(cfg, "gnn.csv", MODEL, split, m, notes=f"best_epoch={best_ep};side=discharge")
        save_predictions(cfg, MODEL, split, te["battery_id"], te["average_voltage"].to_numpy(), pred)
        for sub, obj in (("histories", hist), ("checkpoints", None)):
            d = rdir / sub / MODEL
            d.mkdir(parents=True, exist_ok=True)
            if obj is not None:
                obj.to_csv(d / f"{name}.csv", index=False)
            else:
                torch.save({"state_dict": model.state_dict(), "y_mean": mu, "y_std": sd,
                            "config": cfg["cgcnn"], "split": name}, d / f"{name}.pt")
    print("\nRun: python src/summarize.py")


if __name__ == "__main__":
    main()

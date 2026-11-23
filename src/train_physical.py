"""PHASE 6: train M2b (and optionally M3b) = CGCNN / Siamese CGCNN with PHYSICAL atom features.

Identical protocol to M2 / M3: same frozen splits, hyperparameters, optimiser, LR schedule, L1 loss,
early stopping on VAL MAE, test touched once, same seeds. The only change is the atom input layer
(src/physical.py). Any OOD difference against M2 / M3 is therefore caused by the atom representation.

Run order (Colab T4, from the repo root):
    python src/train_physical.py --model m2b --overfit 50     # must print PASS
    python src/train_physical.py --model m2b --splits all     # 15 splits, ~15 min   (RQ3)
    python src/train_physical.py --model m3b --splits all     # optional, ~20 min
    python src/compare_models.py

Interrupted? Rerun the same command: logged splits are skipped, the current one resumes.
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
from cgcnn import ElectrodeDataset, collate  # noqa: E402
from common import list_splits, load_config, load_split, load_table, log_result, metrics, save_predictions, set_seed, subset  # noqa: E402
from physical import PhysCGCNNRegressor, PhysSiameseCGCNN, build_atom_table  # noqa: E402
from siamese import PairDataset, collate_pairs  # noqa: E402
from train_siamese import already_done, db_version, device  # noqa: E402

SPECS = {
    "m2b": {"name": "M2b_cgcnn_phys", "pair": False},
    "m3b": {"name": "M3b_siamese_phys", "pair": True},
}


def make_model(cfg, table, pair):
    c = cfg["cgcnn"]
    args = (table, c["atom_fea_len"], c["n_conv"], c["h_fea_len"], c["n_gaussians"], cfg["graph"]["cutoff"])
    return PhysSiameseCGCNN(*args) if pair else PhysCGCNNRegressor(*args)


def make_ds(rows, graphs, mu, sd, pair):
    return PairDataset(rows, graphs, mu, sd) if pair else ElectrodeDataset(rows, graphs, "discharge", mu, sd)


def loader(rows, graphs, mu, sd, pair, batch_size=256):
    return torch.utils.data.DataLoader(make_ds(rows, graphs, mu, sd, pair), batch_size=batch_size,
                                       collate_fn=collate_pairs if pair else collate)


@torch.no_grad()
def predict(model, dl, dev, y_mean, y_std):
    model.eval()
    return torch.cat([model(g.to(dev)).cpu() for g, _ in dl]).numpy() * y_std + y_mean


def train_one(cfg, table, pair, tr_rows, va_rows, graphs, seed, epochs, patience, dev,
              log_every=10, resume_path=None):
    """Same loop as train_cgcnn.train_one / train_siamese.train_one."""
    c = cfg["cgcnn"]
    set_seed(seed)
    y_mean, y_std = float(tr_rows["average_voltage"].mean()), float(tr_rows["average_voltage"].std())
    ds_tr = make_ds(tr_rows, graphs, y_mean, y_std, pair)
    gen = torch.Generator().manual_seed(seed)
    dl_tr = torch.utils.data.DataLoader(ds_tr, batch_size=c["batch_size"], shuffle=True,
                                        collate_fn=collate_pairs if pair else collate, generator=gen,
                                        drop_last=len(ds_tr) > c["batch_size"])
    dl_va = loader(va_rows, graphs, y_mean, y_std, pair)
    model = make_model(cfg, table, pair).to(dev)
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
        if resume_path is not None and ep % 5 == 0:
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
        resume_path.unlink()
    return model, (y_mean, y_std), pd.DataFrame(hist), best_epoch


def overfit_test(cfg, table, pair, df, graphs, n, dev):
    split = load_split(cfg, list_splits(cfg, "random")[0], df)
    rows = subset(df, split["train"][:n])
    print(f"[overfit] {n} training samples, train = eval set, no early stopping")
    ocfg = copy.deepcopy(cfg)
    ocfg["cgcnn"]["batch_size"] = min(16, n)
    model, (mu, sd), _, _ = train_one(ocfg, table, pair, rows, rows, graphs, 0, 400, 401, dev, log_every=50)
    mae = float(np.mean(np.abs(predict(model, loader(rows, graphs, mu, sd, pair), dev, mu, sd)
                               - rows["average_voltage"].to_numpy())))
    thr = 0.1 * rows["average_voltage"].std()
    print(f"\n  train MAE after 400 epochs: {mae:.4f} V   (threshold {thr:.4f} V = 10% of target std)")
    print("  PASS  -> proceed." if mae < thr else "  FAIL  -> check atom table / graphs / batching.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--model", choices=sorted(SPECS), default="m2b")
    ap.add_argument("--splits", default="random_s42")
    ap.add_argument("--overfit", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--rerun", action="store_true")
    args = ap.parse_args()
    cfg = load_config(args.config)
    spec = SPECS[args.model]
    name, pair = spec["name"], spec["pair"]
    df = load_table(cfg)
    gp = graph_path(cfg)
    if not gp.exists():
        sys.exit(f"{gp} missing - run src/build_graphs.py first")
    graphs = torch.load(gp)
    table = build_atom_table(cfg)
    dev = device()
    print(f"[{name}] device={dev}, {len(graphs)} graphs, MP database {db_version(cfg)}, "
          f"atom table {tuple(table.shape)} (Magpie, standardised)")

    if args.overfit:
        overfit_test(cfg, table, pair, df, graphs, args.overfit, dev)
        return

    epochs = args.epochs or cfg["cgcnn"]["epochs"]
    rdir = cfg["paths"]["results_dir"]
    done = set() if args.rerun else already_done(cfg, name)
    for sname in list_splits(cfg, args.splits):
        if sname in done:
            print(f"\n== {sname}: already in gnn.csv for {name}, skipping (use --rerun to redo)")
            continue
        split = load_split(cfg, sname, df)
        print(f"\n== {sname}  (train {len(split['train'])} / val {len(split['val'])} / test {len(split['test'])}) ==")
        tr, va, te = (subset(df, split[k]) for k in ("train", "val", "test"))
        resume = rdir / "checkpoints" / name / f"{sname}_RESUME.pt"
        model, (mu, sd), hist, best_ep = train_one(cfg, table, pair, tr, va, graphs, split["seed"], epochs,
                                                   cfg["cgcnn"]["patience"], dev, resume_path=resume)
        pred = predict(model, loader(te, graphs, mu, sd, pair), dev, mu, sd)
        m = metrics(te["average_voltage"], pred)
        log_result(cfg, "gnn.csv", name, split, m,
                   notes=f"best_epoch={best_ep};side={'both' if pair else 'discharge'};atoms=magpie;mp_db={db_version(cfg)}")
        save_predictions(cfg, name, split, te["battery_id"], te["average_voltage"].to_numpy(), pred)
        for sub in ("histories", "checkpoints"):
            (rdir / sub / name).mkdir(parents=True, exist_ok=True)
        hist.to_csv(rdir / "histories" / name / f"{sname}.csv", index=False)
        torch.save({"state_dict": model.state_dict(), "y_mean": mu, "y_std": sd, "config": cfg["cgcnn"],
                    "atoms": "magpie", "split": sname}, rdir / "checkpoints" / name / f"{sname}.pt")
    print("\nNext: python src/compare_models.py")


if __name__ == "__main__":
    main()

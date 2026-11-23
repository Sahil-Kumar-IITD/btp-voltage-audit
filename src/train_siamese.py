"""PHASE 5: train M3 = Siamese CGCNN on BOTH structures of every electrode (RQ4).

Identical protocol to M2 (src/train_cgcnn.py), so any difference is the model:
  same frozen splits, same hyperparameters (configs/default.yaml -> cgcnn), same optimiser,
  LR schedule, L1 loss, early stopping on VAL MAE, test touched once, same seeds.
The only change: the encoder sees the charged AND the discharged structure (src/siamese.py).

Run order (Colab T4, from the repo root):
    python src/train_siamese.py --overfit 50          # must print PASS
    python src/train_siamese.py --splits random_s42   # one run first; expect ~0.3-0.45 V
    python src/train_siamese.py --splits all          # all 15 splits (~2x M2 time per split)
    python src/compare_models.py                      # RQ4 table + paired t-tests

Ablation (optional, only after the main run):
    python src/train_siamese.py --splits all --combine diff     # logged as M3d_siamese_diff

Interrupted (Colab disconnect)? Rerun the SAME command. Splits already in results/gnn.csv
are skipped, and an unfinished split resumes from its last 5-epoch checkpoint
(results/checkpoints/<model>/<split>_RESUME.pt). Use --rerun to force a split again.

Outputs  results/gnn.csv, results/predictions/<model>/*.csv,
         results/histories/<model>/*.csv, results/checkpoints/<model>/*.pt
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_graphs import graph_path  # noqa: E402
from common import list_splits, load_config, load_split, load_table, log_result, metrics, save_predictions, set_seed, subset  # noqa: E402
from siamese import COMBINE_MODES, PairDataset, SiameseCGCNN, collate_pairs  # noqa: E402

MODEL_NAMES = {"concat_diff": "M3_siamese_cgcnn", "diff": "M3d_siamese_diff"}


def device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def make_model(cfg, combine):
    c = cfg["cgcnn"]
    return SiameseCGCNN(c["atom_fea_len"], c["n_conv"], c["h_fea_len"], c["n_gaussians"],
                        cfg["graph"]["cutoff"], combine=combine)


def loader(rows, graphs, mu, sd, batch_size=128):
    return torch.utils.data.DataLoader(PairDataset(rows, graphs, mu, sd), batch_size=batch_size,
                                       collate_fn=collate_pairs)


@torch.no_grad()
def predict(model, dl, dev, y_mean, y_std):
    model.eval()
    out = [model(g.to(dev)).cpu() for g, _ in dl]
    return torch.cat(out).numpy() * y_std + y_mean


def train_one(cfg, tr_rows, va_rows, graphs, seed, epochs, patience, dev, combine,
              log_every=10, resume_path=None):
    """Same loop as train_cgcnn.train_one; only the dataset and model differ."""
    c = cfg["cgcnn"]
    set_seed(seed)
    y_mean, y_std = float(tr_rows["average_voltage"].mean()), float(tr_rows["average_voltage"].std())
    ds_tr = PairDataset(tr_rows, graphs, y_mean, y_std)
    gen = torch.Generator().manual_seed(seed)
    dl_tr = torch.utils.data.DataLoader(ds_tr, batch_size=c["batch_size"], shuffle=True,
                                        collate_fn=collate_pairs, generator=gen,
                                        drop_last=len(ds_tr) > c["batch_size"])
    dl_va = loader(va_rows, graphs, y_mean, y_std)

    model = make_model(cfg, combine).to(dev)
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


def overfit_test(cfg, df, graphs, n, dev, combine):
    split = load_split(cfg, list_splits(cfg, "random")[0], df)
    rows = subset(df, split["train"][:n])
    print(f"[M3 overfit] {n} training samples, train = eval set, no early stopping")
    ocfg = copy.deepcopy(cfg)
    ocfg["cgcnn"]["batch_size"] = min(16, n)
    epochs = 400
    model, (mu, sd), _, _ = train_one(ocfg, rows, rows, graphs, 0, epochs, epochs + 1, dev,
                                      combine, log_every=50)
    pred = predict(model, loader(rows, graphs, mu, sd), dev, mu, sd)
    mae = float(np.mean(np.abs(pred - rows["average_voltage"].to_numpy())))
    thr = 0.1 * rows["average_voltage"].std()
    verdict = "PASS" if mae < thr else "FAIL"
    print(f"\n  train MAE after {epochs} epochs: {mae:.4f} V   (threshold {thr:.4f} V = 10% of target std)")
    print(f"  {verdict}" + ("  -> pair pipeline can fit data. Proceed." if verdict == "PASS"
                            else "  -> broken: check charged/discharged ids, graphs, batching."))


def db_version(cfg) -> str:
    meta = cfg["paths"]["raw_dir"] / "fetch_meta.json"
    try:
        return json.loads(meta.read_text()).get("mp_database_version", "unknown")
    except Exception:
        return "unknown"


def already_done(cfg, model_name) -> set[str]:
    p = cfg["paths"]["results_dir"] / "gnn.csv"
    if not p.exists():
        return set()
    r = pd.read_csv(p)
    return set(r.loc[r["model"] == model_name, "split_name"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--splits", default="random_s42")
    ap.add_argument("--combine", choices=COMBINE_MODES, default="concat_diff")
    ap.add_argument("--overfit", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--rerun", action="store_true", help="retrain splits already in gnn.csv")
    args = ap.parse_args()
    cfg = load_config(args.config)
    model_name = MODEL_NAMES[args.combine]
    df = load_table(cfg)
    gp = graph_path(cfg)
    if not gp.exists():
        sys.exit(f"{gp} missing - run src/build_graphs.py first")
    graphs = torch.load(gp)
    dev = device()
    dbv = db_version(cfg)
    print(f"[{model_name}] device={dev}, {len(graphs)} graphs, MP database {dbv}, combine={args.combine}")

    if args.overfit:
        overfit_test(cfg, df, graphs, args.overfit, dev, args.combine)
        return

    epochs = args.epochs or cfg["cgcnn"]["epochs"]
    rdir = cfg["paths"]["results_dir"]
    done = set() if args.rerun else already_done(cfg, model_name)
    for name in list_splits(cfg, args.splits):
        if name in done:
            print(f"\n== {name}: already in gnn.csv for {model_name}, skipping (use --rerun to redo)")
            continue
        split = load_split(cfg, name, df)
        print(f"\n== {name}  (train {len(split['train'])} / val {len(split['val'])} / "
              f"test {len(split['test'])}) ==")
        tr, va, te = (subset(df, split[k]) for k in ("train", "val", "test"))
        resume = rdir / "checkpoints" / model_name / f"{name}_RESUME.pt"
        model, (mu, sd), hist, best_ep = train_one(cfg, tr, va, graphs, split["seed"], epochs,
                                                   cfg["cgcnn"]["patience"], dev, args.combine,
                                                   resume_path=resume)
        pred = predict(model, loader(te, graphs, mu, sd), dev, mu, sd)
        m = metrics(te["average_voltage"], pred)
        log_result(cfg, "gnn.csv", model_name, split, m,
                   notes=f"best_epoch={best_ep};side=both;combine={args.combine};mp_db={dbv}")
        save_predictions(cfg, model_name, split, te["battery_id"], te["average_voltage"].to_numpy(), pred)
        hd = rdir / "histories" / model_name
        hd.mkdir(parents=True, exist_ok=True)
        hist.to_csv(hd / f"{name}.csv", index=False)
        cd = rdir / "checkpoints" / model_name
        cd.mkdir(parents=True, exist_ok=True)
        torch.save({"state_dict": model.state_dict(), "y_mean": mu, "y_std": sd,
                    "config": cfg["cgcnn"], "combine": args.combine, "split": name}, cd / f"{name}.pt")
    print("\nNext: python src/compare_models.py")


if __name__ == "__main__":
    main()

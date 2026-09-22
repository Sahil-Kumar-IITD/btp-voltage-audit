"""PHASE 3 - Step 3.1: M0, the mean predictor. Predicts mean(y_train) for every test row.

Not a joke entry: it is the variance floor that gives every other MAE its scale.

Outputs  results/baselines.csv, results/predictions/M0_mean/*.csv
Usage    python src/baseline_mean.py [--splits all|random|composition|ood_mnnico|<name>]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import list_splits, load_config, load_split, load_table, log_result, metrics, save_predictions, subset  # noqa: E402

MODEL = "M0_mean"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--splits", default="all")
    args = ap.parse_args()
    cfg = load_config(args.config)
    df = load_table(cfg)
    print(f"[{MODEL}]")
    for name in list_splits(cfg, args.splits):
        split = load_split(cfg, name, df)
        mu = subset(df, split["train"])["average_voltage"].mean()
        te = subset(df, split["test"])
        pred = np.full(len(te), mu)
        m = metrics(te["average_voltage"], pred)
        log_result(cfg, "baselines.csv", MODEL, split, m)
        save_predictions(cfg, MODEL, split, te["battery_id"], te["average_voltage"], pred)
    print("Next: python src/baseline_composition.py")


if __name__ == "__main__":
    main()

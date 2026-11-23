"""Shared utilities used by every script in the BTP pipeline.

Rules this module enforces:
  * one config file drives everything (configs/default.yaml)
  * every result row carries its split scheme, seed and git commit
  * splits are loaded from frozen JSON and verified against the data table
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import random
import re
import subprocess
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]

RESULT_COLUMNS = [
    "model", "split_scheme", "split_name", "seed",
    "mae", "rmse", "r2", "n_train", "n_val", "n_test",
    "timestamp", "commit", "notes",
]


# --------------------------------------------------------------------------- config
def load_config(path: str | os.PathLike | None = None) -> dict:
    path = Path(path) if path else ROOT / "configs" / "default.yaml"
    if not path.is_absolute():
        path = ROOT / path
    with open(path) as f:
        cfg = yaml.safe_load(f)
    cfg["paths"] = {k: ROOT / v for k, v in cfg["paths"].items()}
    cfg["_config_file"] = str(path.relative_to(ROOT))
    return cfg


def load_env() -> None:
    """Minimal .env reader (avoids a python-dotenv dependency)."""
    env = ROOT / ".env"
    if not env.exists():
        return
    for line in env.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


# --------------------------------------------------------------------------- seeding
def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


# --------------------------------------------------------------------------- metrics
def metrics(y_true, y_pred) -> dict:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    err = y_pred - y_true
    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((y_true - y_true.mean()) ** 2))
    return {
        "mae": float(np.mean(np.abs(err))),
        "rmse": float(np.sqrt(np.mean(err ** 2))),
        "r2": float(1 - ss_res / ss_tot) if ss_tot > 0 else float("nan"),
    }


# --------------------------------------------------------------------------- git / logging
def git_commit() -> str:
    try:
        h = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT,
                                    stderr=subprocess.DEVNULL).decode().strip()
        dirty = subprocess.check_output(["git", "status", "--porcelain", "--", "src", "configs"],
                                        cwd=ROOT, stderr=subprocess.DEVNULL).decode().strip()
        return h + ("-dirty" if dirty else "")
    except Exception:
        return "nogit"


def log_result(cfg: dict, csv_name: str, model: str, split: dict, m: dict,
               notes: str = "", unit: str = "V") -> None:
    """Append one result row. Never retype numbers from a terminal into the thesis."""
    out = cfg["paths"]["results_dir"] / csv_name
    out.parent.mkdir(parents=True, exist_ok=True)
    row = {
        "model": model,
        "split_scheme": split["scheme"],
        "split_name": split["name"],
        "seed": split["seed"],
        "mae": round(m["mae"], 5),
        "rmse": round(m["rmse"], 5),
        "r2": round(m["r2"], 5),
        "n_train": len(split["train"]),
        "n_val": len(split["val"]),
        "n_test": len(split["test"]),
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "commit": git_commit(),
        "notes": notes,
    }
    new = not out.exists()
    with open(out, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=RESULT_COLUMNS)
        if new:
            w.writeheader()
        w.writerow(row)
    print(f"  logged -> {out.relative_to(ROOT)}: {model} | {split['name']} | "
          f"MAE {m['mae']:.4f} {unit} | RMSE {m['rmse']:.4f} {unit} | R2 {m['r2']:.3f}")


def save_predictions(cfg: dict, model: str, split: dict, ids, y_true, y_pred,
                     extra: dict | None = None) -> Path:
    """Per-sample predictions: needed later for parity plots, error analysis, ensembles."""
    d = cfg["paths"]["results_dir"] / "predictions" / model
    d.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame({"battery_id": list(ids), "y_true": y_true, "y_pred": y_pred})
    for k, v in (extra or {}).items():
        df[k] = v
    path = d / f"{split['name']}.csv"
    df.to_csv(path, index=False)
    return path


# --------------------------------------------------------------------------- data + splits
def load_table(cfg: dict) -> pd.DataFrame:
    path = cfg["paths"]["table"]
    if not path.exists():
        raise FileNotFoundError(f"{path} missing - run src/clean_data.py first")
    return pd.read_parquet(path)


def table_fingerprint(df: pd.DataFrame) -> str:
    """Hash of the set of battery_ids. Splits store this so a changed table is detected."""
    ids = "\n".join(sorted(df["battery_id"].astype(str)))
    return hashlib.sha256(ids.encode()).hexdigest()[:16]


SPLIT_RE = re.compile(r"^(?P<scheme>.+)_s(?P<seed>\d+)$")


def list_splits(cfg: dict, pattern: str = "all") -> list[str]:
    d = cfg["paths"]["splits_dir"]
    names = sorted(p.stem for p in d.glob("*.json"))
    if not names:
        raise FileNotFoundError(f"No splits in {d} - run src/make_splits.py first")
    if pattern == "all":
        return names
    sel = [n for n in names if n == pattern or n.startswith(pattern)]
    if not sel:
        raise ValueError(f"No split matches '{pattern}'. Available: {names}")
    return sel


def load_split(cfg: dict, name: str, df: pd.DataFrame | None = None) -> dict:
    path = cfg["paths"]["splits_dir"] / f"{name}.json"
    with open(path) as f:
        split = json.load(f)
    if df is not None:
        fp = table_fingerprint(df)
        if split["meta"]["table_fingerprint"] != fp:
            raise RuntimeError(
                f"Split {name} was built on a different data table "
                f"({split['meta']['table_fingerprint']} vs {fp}). The table changed after "
                f"splits were frozen - results would not be comparable. Investigate before continuing.")
    return split


def subset(df: pd.DataFrame, ids: list[str]) -> pd.DataFrame:
    """Rows in the exact order of `ids`."""
    return df.set_index("battery_id").loc[ids].reset_index()

"""PHASE 3 - Step 3.2: M1, composition-only baseline. Magpie features -> XGBoost, Optuna-tuned.

NO crystal structure is used. At N ~ 3,600 Matbench suggests this may be genuinely
competitive with GNNs, so it is tuned seriously (100 Optuna trials per split, on val only).
A weak baseline would make every structural claim in the thesis worthless.

  --sides discharge  (default)  features of the discharged formula       -> model M1_magpie_xgb
  --sides both                   discharged + charged + their difference  -> model M1b_magpie_xgb_pair

Outputs  data/features/magpie.parquet (cache), results/baselines.csv,
         results/predictions/<model>/*.csv, results/best_params/<model>.json
Usage    python src/baseline_composition.py [--splits random] [--n-trials 100] [--sides both]
"""
from __future__ import annotations

import argparse
import inspect
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, list_splits, load_config, load_split, load_table, log_result, metrics, save_predictions, set_seed, subset  # noqa: E402

warnings.filterwarnings("ignore")


# --------------------------------------------------------------------------- features
def magpie_features(cfg: dict, formulas: list[str]) -> pd.DataFrame:
    """Magpie ElementProperty features per reduced formula, cached to disk."""
    from matminer.featurizers.composition import ElementProperty
    from pymatgen.core import Composition

    cache = cfg["paths"]["features_dir"] / "magpie.parquet"
    cached = pd.read_parquet(cache) if cache.exists() else pd.DataFrame()
    todo = sorted(set(formulas) - set(cached.index))
    if todo:
        kw = {"impute_nan": True} if "impute_nan" in inspect.signature(ElementProperty.from_preset).parameters else {}
        ep = ElementProperty.from_preset("magpie", **kw)
        print(f"  featurising {len(todo)} formulas with Magpie ({len(cached)} cached)")
        rows = [ep.featurize(Composition(f)) for f in todo]
        new = pd.DataFrame(rows, index=todo, columns=ep.feature_labels())
        cached = pd.concat([cached, new])
        cache.parent.mkdir(parents=True, exist_ok=True)
        cached.to_parquet(cache)
    return cached.loc[list(formulas)]


def build_X(cfg: dict, df: pd.DataFrame, sides: str) -> pd.DataFrame:
    d = magpie_features(cfg, df["reduced_formula_discharge"].tolist())
    d.index = df["battery_id"]
    d = d.add_prefix("d_")
    if sides == "discharge":
        return d
    c = magpie_features(cfg, df["reduced_formula_charge"].tolist())
    c.index = df["battery_id"]
    c = c.add_prefix("c_")
    delta = pd.DataFrame(d.to_numpy() - c.to_numpy(), index=d.index,
                         columns=[k.replace("d_", "delta_", 1) for k in d.columns])
    return pd.concat([d, c, delta], axis=1)


# --------------------------------------------------------------------------- model
def make_model(params: dict, seed: int):
    from xgboost import XGBRegressor
    return XGBRegressor(n_estimators=3000, early_stopping_rounds=100, eval_metric="mae",
                        tree_method="hist", random_state=seed, n_jobs=-1, verbosity=0, **params)


def tune(Xtr, ytr, Xva, yva, seed: int, n_trials: int) -> dict:
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    def objective(trial):
        p = {
            "max_depth": trial.suggest_int("max_depth", 3, 10),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "subsample": trial.suggest_float("subsample", 0.5, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.3, 1.0),
            "min_child_weight": trial.suggest_float("min_child_weight", 1, 20, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10, log=True),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 10, log=True),
        }
        m = make_model(p, seed)
        m.fit(Xtr, ytr, eval_set=[(Xva, yva)], verbose=False)
        return float(np.mean(np.abs(m.predict(Xva) - yva)))

    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    return study.best_params


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--splits", default="all")
    ap.add_argument("--n-trials", type=int, default=None)
    ap.add_argument("--sides", choices=["discharge", "both"], default="discharge")
    args = ap.parse_args()
    cfg = load_config(args.config)
    n_trials = args.n_trials or cfg["magpie_xgb"]["n_trials"]
    model_name = "M1_magpie_xgb" if args.sides == "discharge" else "M1b_magpie_xgb_pair"
    df = load_table(cfg)
    X_all = build_X(cfg, df, args.sides)
    y_all = df.set_index("battery_id")["average_voltage"]
    print(f"[{model_name}] {X_all.shape[1]} composition features, {n_trials} Optuna trials per split")

    pdir = cfg["paths"]["results_dir"] / "best_params"
    pdir.mkdir(parents=True, exist_ok=True)
    pfile = pdir / f"{model_name}.json"
    all_params = json.loads(pfile.read_text()) if pfile.exists() else {}

    for name in list_splits(cfg, args.splits):
        split = load_split(cfg, name, df)
        set_seed(split["seed"])
        Xtr, ytr = X_all.loc[split["train"]].to_numpy(), y_all.loc[split["train"]].to_numpy()
        Xva, yva = X_all.loc[split["val"]].to_numpy(), y_all.loc[split["val"]].to_numpy()
        Xte, yte = X_all.loc[split["test"]].to_numpy(), y_all.loc[split["test"]].to_numpy()
        best = tune(Xtr, ytr, Xva, yva, split["seed"], n_trials)
        model = make_model(best, split["seed"])
        model.fit(Xtr, ytr, eval_set=[(Xva, yva)], verbose=False)
        pred = model.predict(Xte)
        m = metrics(yte, pred)
        log_result(cfg, "baselines.csv", model_name, split, m,
                   notes=f"trials={n_trials};best_iter={model.best_iteration}")
        save_predictions(cfg, model_name, split, split["test"], yte, pred)
        all_params[name] = {**best, "best_iteration": int(model.best_iteration)}
        pfile.write_text(json.dumps(all_params, indent=1))
    print(f"Best hyperparameters -> {pfile.relative_to(ROOT)}")
    print("Checkpoint 3: results/baselines.csv now has real numbers. Run: python src/summarize.py")


if __name__ == "__main__":
    main()

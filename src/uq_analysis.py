"""PHASE 8 - Step 8.2: is the ensemble uncertainty CALIBRATED and USEFUL? (Gap 5)

For every ensemble (results/ensembles/<model>/<split>/member*.csv):
  mu    = mean of the member predictions        (the ensemble prediction)
  sigma = standard deviation across members      (the uncertainty)
Recalibration: one scale factor s fitted on the VALIDATION set only (variance scaling,
  s^2 = mean[(y - mu)^2 / sigma^2] on val, the maximum-likelihood value); test uses sigma_cal = s * sigma.

Test-set metrics, per split, then mean +- s.d. over seeds for each protocol:
  MAE(mu) and mean single-member MAE      does averaging members help accuracy?
  NLL (Gaussian, per electrode)            lower = better probabilistic prediction
  coverage of 68% / 95% intervals          should be close to 68% / 95%
  miscalibration area                      mean |observed - expected| coverage over 1..99% intervals (0 = perfect)
  Spearman rho(|error|, sigma)             does larger uncertainty mean larger error?
  MAE of the 50% most confident            selective prediction: keep only the confident half
  OOD AUROC (ood_mnnico only)              can sigma tell withheld Mn/Ni/Co test electrodes apart from
                                           in-distribution val electrodes? (0.5 = no, 1 = perfectly)

Outputs  results/uq_report.md, results/figures/uq_*.png,
         results/gnn.csv rows "<model>_ens<K>" (ensemble mean), results/predictions/<model>_ens<K>/*.csv (with sigma)
Usage    python src/uq_analysis.py
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, load_config, load_split, load_table, log_result, metrics, save_predictions  # noqa: E402

LEVELS = np.linspace(0.01, 0.99, 99)
SCHEMES = ["random", "composition", "ood_mnnico"]
LABEL = {"random": "Random", "composition": "Composition-aware", "ood_mnnico": "OOD (Mn/Ni/Co)"}


def load_ensemble(d: Path):
    files = sorted(d.glob("member*.csv"))
    if len(files) < 2:
        return None
    ms = [pd.read_csv(f) for f in files]
    base = ms[0][["battery_id", "part", "y_true"]].copy()
    P = np.stack([m["y_pred"].to_numpy() for m in ms], axis=1)
    base["mu"], base["sigma"] = P.mean(1), np.maximum(P.std(1, ddof=1), 1e-6)
    base["member_abs_err"] = np.abs(P - base["y_true"].to_numpy()[:, None]).mean(1)
    return base, len(files)


def coverage_curve(z: np.ndarray) -> np.ndarray:
    q = stats.norm.ppf((1 + LEVELS) / 2)
    return np.array([(np.abs(z) <= qi).mean() for qi in q])


def auroc(pos: np.ndarray, neg: np.ndarray) -> float:
    """P(sigma of a random positive > sigma of a random negative); Mann-Whitney U / (n_pos n_neg)."""
    u = stats.mannwhitneyu(pos, neg, alternative="two-sided").statistic
    return float(u / (len(pos) * len(neg)))


def split_metrics(E: pd.DataFrame) -> dict:
    va, te = E[E.part == "val"], E[E.part == "test"]
    s = float(np.sqrt(np.mean(((va.y_true - va.mu) / va.sigma) ** 2)))
    err = te.y_true.to_numpy() - te.mu.to_numpy()
    sig = s * te.sigma.to_numpy()
    z = err / sig
    cov = coverage_curve(z)
    keep = np.argsort(sig)[: len(sig) // 2]
    return {
        "mae": float(np.mean(np.abs(err))), "member_mae": float(te.member_abs_err.mean()),
        "scale": s, "mean_sigma": float(sig.mean()),
        "nll": float(np.mean(0.5 * np.log(2 * np.pi * sig ** 2) + 0.5 * z ** 2)),
        "cov68": float((np.abs(z) <= 1.0).mean()), "cov95": float((np.abs(z) <= 1.96).mean()),
        "mca": float(np.mean(np.abs(cov - LEVELS))),
        "rho": float(stats.spearmanr(np.abs(err), sig).statistic),
        "mae_conf50": float(np.mean(np.abs(err[keep]))),
        "auroc_ood": auroc(te.sigma.to_numpy(), va.sigma.to_numpy()),
        "_cov": cov, "_err": err, "_sig": sig,
    }


def ms(x) -> str:
    x = np.asarray(x, float)
    return f"{x.mean():.3f} ± {x.std(ddof=1):.3f}" if len(x) > 1 else f"{x.mean():.3f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    df = load_table(cfg)
    rdir = cfg["paths"]["results_dir"]
    fdir = rdir / "figures"
    fdir.mkdir(parents=True, exist_ok=True)
    root = rdir / "ensembles"
    if not root.exists():
        sys.exit("No ensembles yet - run src/train_ensemble.py first.")
    els = df.set_index("battery_id")["elements_discharge"].str.split("|")

    L = ["# Phase 8 — uncertainty quantification with deep ensembles", "",
         "σ = spread of the ensemble members, rescaled by one factor fitted on the validation set only. "
         "Test metrics, mean ± s.d. over seeds.", ""]
    for mdir in sorted(p for p in root.iterdir() if p.is_dir()):
        model = mdir.name
        res = {s: [] for s in SCHEMES}
        K = None
        for sdir in sorted(p for p in mdir.iterdir() if p.is_dir()):
            loaded = load_ensemble(sdir)
            if loaded is None:
                continue
            E, K = loaded
            scheme = next((s for s in SCHEMES if sdir.name.startswith(s)), None)
            if scheme is None:
                continue
            m = split_metrics(E)
            m["split"] = sdir.name
            m["_te"] = E[E.part == "test"].copy()
            res[scheme].append(m)
            # log the ensemble mean like any other model, with its calibrated sigma
            split = load_split(cfg, sdir.name, df)
            te = m["_te"]
            ename = f"{model}_ens{K}"
            log_result(cfg, "gnn.csv", ename, split, metrics(te.y_true, te.mu),
                       notes=f"ensemble of {K};val-scale={m['scale']:.3f}")
            save_predictions(cfg, ename, split, te.battery_id, te.y_true.to_numpy(), te.mu.to_numpy(),
                             extra={"sigma": m["_sig"]})
        done = [s for s in SCHEMES if res[s]]
        if not done:
            continue
        L += [f"## {model} — ensemble of {K}", "",
              "| Metric | " + " | ".join(f"{LABEL[s]} (n={len(res[s])})" for s in done) + " | Ideal |",
              "|---|" + "---|" * len(done) + "---|"]
        rows = [("MAE ensemble mean (V)", "mae", "lower"), ("MAE single member (V)", "member_mae", "lower"),
                ("Mean σ after recalibration (V)", "mean_sigma", "≈ RMSE"), ("Recalibration factor s", "scale", "1"),
                ("NLL", "nll", "lower"), ("Coverage of 68% interval", "cov68", "0.68"),
                ("Coverage of 95% interval", "cov95", "0.95"), ("Miscalibration area", "mca", "0"),
                ("Spearman ρ(abs error, σ)", "rho", "> 0"), ("MAE of most-confident 50% (V)", "mae_conf50", "lower")]
        for lab, key, ideal in rows:
            L.append(f"| {lab} | " + " | ".join(ms([m[key] for m in res[s]]) for s in done) + f" | {ideal} |")
        if res["ood_mnnico"]:
            a = [m["auroc_ood"] for m in res["ood_mnnico"]]
            L += ["", f"**OOD detection:** AUROC of σ for withheld Mn/Ni/Co test electrodes vs in-distribution "
                      f"validation electrodes = **{ms(a)}** (0.5 = uncertainty cannot tell them apart, 1 = perfect)."]
            te = pd.concat(m["_te"].assign(sig=m["_sig"]) for m in res["ood_mnnico"])
            te_el = els.reindex(te.battery_id).to_numpy()
            L += ["", "| OOD element | n | mean σ (V) | MAE (V) |", "|---|---|---|---|"]
            for e in cfg["splits"]["ood_elements"]:
                mask = np.array([isinstance(x, list) and e in x for x in te_el])
                if mask.any():
                    L.append(f"| {e} | {mask.sum() // max(len(res['ood_mnnico']), 1)} | {te.sig[mask].mean():.3f} | "
                             f"{np.abs(te.y_true[mask] - te.mu[mask]).mean():.3f} |")
        L.append("")

        # ---- figures: calibration curve, error vs sigma, retention curve
        fig, ax = plt.subplots(1, 3, figsize=(15, 4.6))
        for s in done:
            cov = np.mean([m["_cov"] for m in res[s]], axis=0)
            ax[0].plot(LEVELS, cov, label=LABEL[s])
            err = np.concatenate([m["_err"] for m in res[s]])
            sig = np.concatenate([m["_sig"] for m in res[s]])
            ax[1].scatter(sig, np.abs(err), s=4, alpha=0.3, label=LABEL[s])
            order = np.argsort(sig)
            frac = np.arange(1, len(order) + 1) / len(order)
            ax[2].plot(frac, np.cumsum(np.abs(err[order])) / np.arange(1, len(order) + 1), label=LABEL[s])
        ax[0].plot([0, 1], [0, 1], "k--", lw=1)
        ax[0].set(xlabel="Expected coverage", ylabel="Observed coverage", title="Calibration (test)")
        ax[1].set(xlabel="σ (V)", ylabel="|error| (V)", title="Error vs uncertainty")
        ax[2].set(xlabel="Fraction kept (most confident first)", ylabel="MAE of kept (V)", title="Selective prediction")
        for a in ax:
            a.legend(fontsize=8)
        fig.suptitle(f"{model} — ensemble of {K}")
        fig.tight_layout()
        fig.savefig(fdir / f"uq_{model}.png", dpi=200)
        plt.close(fig)
        L += [f"![uq {model}](figures/uq_{model}.png)", ""]

    out = rdir / "uq_report.md"
    out.write_text("\n".join(L) + "\n")
    print("\n".join(L))
    print(f"Saved -> {out.relative_to(ROOT)} and figures in {fdir.relative_to(ROOT)}/")


if __name__ == "__main__":
    main()

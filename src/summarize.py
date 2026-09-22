"""Aggregate every results/*.csv into the thesis headline table, plus parity plots.

Outputs
  results/summary.md                 models x split schemes, MAE mean ± std over seeds
  results/figures/parity_<model>.png one panel per split scheme (all seeds pooled)

Usage   python src/summarize.py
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

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, load_config  # noqa: E402

SCHEMES = ["random", "composition", "ood_mnnico"]


def cell(s: pd.Series) -> str:
    if len(s) == 0:
        return "—"
    sd = s.std(ddof=1) if len(s) > 1 else float("nan")
    return f"{s.mean():.3f} ± {sd:.3f} (n={len(s)})" if len(s) > 1 else f"{s.mean():.3f} (n=1)"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    rdir = cfg["paths"]["results_dir"]
    frames = [pd.read_csv(p) for p in rdir.glob("*.csv")
              if p.name in ("baselines.csv", "gnn.csv") or p.name.startswith("results_")]
    if not frames:
        sys.exit("No result CSVs yet.")
    res = pd.concat(frames)
    # if a split was re-run, keep only its most recent row
    res = res.sort_values("timestamp").drop_duplicates(["model", "split_name"], keep="last")
    models = sorted(res["model"].unique())

    lines = ["# Results summary", "",
             "Test MAE in volts vs Materials Project GGA+U average voltage; mean ± std over seeds.", ""]
    for metric in ("mae", "rmse"):
        lines += [f"## {metric.upper()} (V)", "",
                  "| Model | " + " | ".join(SCHEMES) + " |",
                  "|---|" + "---|" * len(SCHEMES)]
        for m in models:
            r = res[res.model == m]
            lines.append(f"| {m} | " + " | ".join(cell(r[r.split_scheme == s][metric]) for s in SCHEMES) + " |")
        lines.append("")

    # inflation: how much worse is the honest split than the random one
    lines += ["## Degradation vs random split (MAE ratio)", "",
              "| Model | composition / random | ood_mnnico / random |", "|---|---|---|"]
    for m in models:
        r = res[res.model == m].groupby("split_scheme")["mae"].mean()
        f = lambda s: f"{r[s] / r['random']:.2f}×" if s in r and "random" in r else "—"  # noqa: E731
        lines.append(f"| {m} | {f('composition')} | {f('ood_mnnico')} |")
    lines.append("")
    (rdir / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))

    # parity plots
    fdir = rdir / "figures"
    fdir.mkdir(parents=True, exist_ok=True)
    for m in models:
        pdir = rdir / "predictions" / m
        if not pdir.exists():
            continue
        fig, axes = plt.subplots(1, 3, figsize=(13, 4.3), sharex=True, sharey=True)
        for ax, s in zip(axes, SCHEMES):
            files = sorted(pdir.glob(f"{s}_s*.csv"))
            if not files:
                ax.set_title(f"{s}: no runs")
                continue
            p = pd.concat(pd.read_csv(f) for f in files)
            ax.scatter(p.y_true, p.y_pred, s=6, alpha=0.4)
            lo, hi = min(p.y_true.min(), p.y_pred.min()), max(p.y_true.max(), p.y_pred.max())
            ax.plot([lo, hi], [lo, hi], "k--", lw=1)
            mae = np.mean(np.abs(p.y_true - p.y_pred))
            ax.set_title(f"{s}  (MAE {mae:.3f} V, {len(files)} seeds)")
            ax.set_xlabel("DFT average voltage (V)")
        axes[0].set_ylabel("Predicted (V)")
        fig.suptitle(m)
        fig.tight_layout()
        fig.savefig(fdir / f"parity_{m}.png", dpi=200)
        plt.close(fig)
    print(f"\nSaved {(rdir / 'summary.md').relative_to(ROOT)} and parity plots in "
          f"{fdir.relative_to(ROOT)}/")


if __name__ == "__main__":
    main()

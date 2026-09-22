"""PHASE 1 - Step 1.5: exploratory data analysis.

Outputs
  results/figures/eda_voltage_hist.png
  results/figures/eda_capacity_hist.png
  results/figures/eda_element_frequency.png
  results/figures/eda_atoms_per_cell.png
  results/eda_summary.md          -> Checkpoint 1: N, voltage distribution, Mn/Ni/Co count

Usage
  python src/eda.py
"""
from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, load_config, load_table  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    df = load_table(cfg)
    fdir = cfg["paths"]["results_dir"] / "figures"
    fdir.mkdir(parents=True, exist_ok=True)
    ood = "/".join(cfg["splits"]["ood_elements"])

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.hist(df.loc[~df.contains_ood, "average_voltage"], bins=50, alpha=0.7, label=f"no {ood}")
    ax.hist(df.loc[df.contains_ood, "average_voltage"], bins=50, alpha=0.7, label=f"contains {ood}")
    ax.set_xlabel("Average voltage vs Li/Li$^+$ (V)")
    ax.set_ylabel("Count")
    ax.set_title(f"MP Li insertion electrodes (N={len(df)})")
    ax.legend()
    fig.tight_layout()
    fig.savefig(fdir / "eda_voltage_hist.png", dpi=200)
    plt.close(fig)

    if "capacity_grav" in df:
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.hist(df["capacity_grav"].dropna(), bins=50)
        ax.set_xlabel("Gravimetric capacity (mAh/g)")
        ax.set_ylabel("Count")
        fig.tight_layout()
        fig.savefig(fdir / "eda_capacity_hist.png", dpi=200)
        plt.close(fig)

    counts = Counter(e for s in df["elements_discharge"] for e in s.split("|"))
    top = counts.most_common(30)
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.bar([t[0] for t in top], [t[1] for t in top])
    ax.set_ylabel("Electrodes containing element")
    ax.set_title("Element frequency (discharged phase), top 30")
    fig.tight_layout()
    fig.savefig(fdir / "eda_element_frequency.png", dpi=200)
    plt.close(fig)

    has_struct = df["n_atoms_discharge"].notna().any()
    if has_struct:
      fig, ax = plt.subplots(figsize=(6, 4))
      ax.hist(df["n_atoms_discharge"], bins=50)
      ax.set_xlabel("Atoms per unit cell (discharged)")
      ax.set_ylabel("Count")
      fig.tight_layout()
      fig.savefig(fdir / "eda_atoms_per_cell.png", dpi=200)
      plt.close(fig)

    v = df["average_voltage"]
    per_el = {e: int(df["elements_discharge"].str.split("|").map(lambda s: e in s).sum())
              for e in cfg["splits"]["ood_elements"]}
    lines = [
        "# EDA summary (Checkpoint 1)", "",
        "| Quantity | Value |", "|---|---|",
        f"| N electrodes | {len(df)} |",
        f"| Voltage mean ± std (V) | {v.mean():.3f} ± {v.std():.3f} |",
        f"| Voltage median [IQR] (V) | {v.median():.3f} [{v.quantile(.25):.3f}, {v.quantile(.75):.3f}] |",
        f"| Voltage min / max (V) | {v.min():.3f} / {v.max():.3f} |",
        f"| MAE of predicting the global mean (V) | {(v - v.mean()).abs().mean():.3f} |",
        f"| Contains {ood} | {int(df.contains_ood.sum())} ({100 * df.contains_ood.mean():.1f}%) |",
        *[f"| &nbsp;&nbsp;contains {e} | {n} |" for e, n in per_el.items()],
        f"| Unique discharged reduced formulas | {df.reduced_formula_discharge.nunique()} |",
        f"| Unique charged reduced formulas | {df.reduced_formula_charge.nunique()} |",
        (f"| Atoms/cell median (max) | {int(df.n_atoms_discharge.median())} ({int(df.n_atoms_discharge.max())}) |"
         if has_struct else "| Atoms/cell | structures not yet downloaded |"),
        f"| Distinct elements | {len(counts)} |",
    ]
    if "num_steps" in df and df["num_steps"].notna().any():
        lines.append(f"| Multi-step electrodes (num_steps>1) | {int((df.num_steps > 1).sum())} |")
    lines += ["", "The 'MAE of predicting the global mean' row is roughly what M0 will score: "
              "the floor every model must beat."]
    (cfg["paths"]["results_dir"] / "eda_summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\nFigures -> {fdir.relative_to(ROOT)}/   Next: python src/make_splits.py")


if __name__ == "__main__":
    main()

"""PHASE 9.3: build the interactive screening tool from results/screening_predictions.csv.

  --embed (default)  results/screening_tool.html, one self-contained file (data inlined; opens offline)
  --split DIR        DIR/index.html + DIR/data.json (for hosting; the page fetches data.json)

Usage   python src/build_screening_tool.py [--split results/screening_site]
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, load_config  # noqa: E402

PAGE = Path(__file__).with_name("screening_tool_template.html")


def r(x, n):
    return None if x is None or not np.isfinite(x) else round(float(x), n)


def rows(df: pd.DataFrame, models: list[str]) -> list[dict]:
    out = []
    for t in df.itertuples():
        d = {"i": t.battery_id, "d": t.formula_discharge, "c": t.formula_charge,
             "a": t.id_discharge, "b": t.id_charge, "el": t.elements_discharge,
             "v": r(t.v_dft, 3), "q": r(t.q, 1), "e": r(t.e_dft, 0),
             "st": r(getattr(t, "stability_discharge", np.nan), 3), "n": int(getattr(t, "num_steps", 1) or 1)}
        for m in models:
            d[m] = [r(getattr(t, f"v_{m}"), 3), r(getattr(t, f"sigma_v_{m}"), 3)]
        out.append(d)
    return out


def meta(cfg, df, models) -> dict:
    rdir = cfg["paths"]["results_dir"]
    info = json.loads((rdir / "screening_meta.json").read_text()) if (rdir / "screening_meta.json").exists() else {}
    m = {"n": len(df), "date": date.today().isoformat(), "folds": info.get("folds", 5),
         "members": info.get("members", 5), "models": models, "mae": {}}
    for k in models:
        m["mae"][k] = round(float(np.mean(np.abs(df[f"v_{k}"] - df["v_dft"]))), 3)
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--split", default=None, help="write DIR/index.html + DIR/data.json instead of one file")
    args = ap.parse_args()
    cfg = load_config(args.config)
    rdir = cfg["paths"]["results_dir"]
    df = pd.read_csv(rdir / "screening_predictions.csv")
    models = [m for m in ("m4d", "m1") if f"v_{m}" in df]
    data = rows(df, models)
    html = PAGE.read_text().replace("__META__", json.dumps(meta(cfg, df, models)))
    if args.split:
        out = Path(args.split)
        out = out if out.is_absolute() else ROOT / out
        out.mkdir(parents=True, exist_ok=True)
        (out / "data.json").write_text(json.dumps(data, separators=(",", ":")))
        (out / "index.html").write_text(html.replace("__DATA__", "null"))
        print(f"Saved -> {out}/index.html + data.json ({len(data)} electrodes)")
    else:
        p = rdir / "screening_tool.html"
        p.write_text(html.replace("__DATA__", json.dumps(data, separators=(",", ":"))))
        print(f"Saved -> {p.relative_to(ROOT)} ({len(data)} electrodes, {p.stat().st_size / 1e6:.1f} MB). Open it in a browser.")


if __name__ == "__main__":
    main()

"""Is our pinned Materials Project data still the most correct? Check against the LIVE database.

All results are pinned to the MP version recorded in data/raw/fetch_meta.json (v2026.04.13).
Re-fetching would change the table, break the frozen-split fingerprints and make M0-M3
incomparable. So we do NOT re-fetch. Instead this script pulls the live Li insertion
electrodes into a SEPARATE folder and diffs them against what we used.

As of Nov 2026 the live version is v2026.09.28. Its release notes change only the
GGA_GGA+U_R2SCAN mixed-hull thermo data and a chemenv schema; insertion electrodes are built
on the GGA_GGA+U hull and were unchanged since v2025.09.25 (per the v2026.04.13 notes).
This script verifies that claim electrode by electrode.

Never writes to data/raw/. Output:
  data/db_check/electrodes_<live_version>.json     live snapshot (for the record)
  results/db_version_check.json                    verdict + counts  (cite in thesis)

Usage   python src/check_db_version.py        # needs MP_API_KEY in .env and mp-api >= 0.47.0
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, load_config, load_env, load_table  # noqa: E402

FIELDS = ["average_voltage", "capacity_grav", "id_charge", "id_discharge",
          "formula_charge", "formula_discharge"]
TOL_V = 1e-4        # V
TOL_CAP = 1e-2      # mAh/g


def _mpv():
    from importlib.metadata import version
    try:
        return version('mp-api')
    except Exception:
        return 'unknown'


def endpoint(mpr):
    if hasattr(mpr, "materials") and hasattr(mpr.materials, "insertion_electrodes"):
        return mpr.materials.insertion_electrodes
    return mpr.insertion_electrodes


def fetch_live(mpr, ion: str) -> pd.DataFrame:
    try:
        docs = endpoint(mpr).search(working_ion=ion, fields=FIELDS)
    except Exception as e:
        print(f"  field-restricted query failed ({e}); retrying with all fields")
        docs = endpoint(mpr).search(working_ion=ion)
    rows = []
    for d in docs:
        if not isinstance(d, dict):
            d = d.model_dump() if hasattr(d, "model_dump") else d.dict()
        rows.append({k: d.get(k) for k in FIELDS})
    return pd.DataFrame(rows)


def with_key(df: pd.DataFrame) -> pd.DataFrame:
    """Same key as clean_data.py: battery_id if MP returned one, else '<id_charge>__<id_discharge>'."""
    df = df.copy()
    built = df["id_charge"].astype(str) + "__" + df["id_discharge"].astype(str)
    if "battery_id" not in df or df["battery_id"].isna().all():
        df["battery_id"] = built
    else:
        df["battery_id"] = df["battery_id"].where(df["battery_id"].notna(), built).astype(str)
    return df


def diff(old: pd.DataFrame, new: pd.DataFrame) -> dict:
    old = old.drop_duplicates("battery_id").set_index("battery_id")
    new = new.drop_duplicates("battery_id").set_index("battery_id")
    both = old.index.intersection(new.index)
    o, n = old.loc[both], new.loc[both]
    dv = (pd.to_numeric(o["average_voltage"]) - pd.to_numeric(n["average_voltage"])).abs()
    dc = (pd.to_numeric(o["capacity_grav"]) - pd.to_numeric(n["capacity_grav"])).abs()
    ids = (o["id_charge"].astype(str) != n["id_charge"].astype(str)) | \
          (o["id_discharge"].astype(str) != n["id_discharge"].astype(str))
    return {
        "n_compared": int(len(both)),
        "missing_in_live": sorted(map(str, old.index.difference(new.index))),
        "voltage_changed": sorted(map(str, dv[dv > TOL_V].index)),
        "max_abs_voltage_change_V": float(dv.max()) if len(dv) else 0.0,
        "capacity_changed": sorted(map(str, dc[dc > TOL_CAP].index)),
        "structure_ids_changed": sorted(map(str, ids[ids].index)),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    load_env()
    key = os.environ.get("MP_API_KEY")
    if not key or key == "your_key_here":
        sys.exit("MP_API_KEY not set (.env).")
    from mp_api.client import MPRester

    meta = json.loads((cfg["paths"]["raw_dir"] / "fetch_meta.json").read_text())
    pinned = meta.get("mp_database_version", "unknown")
    raw = with_key(pd.DataFrame(json.loads((cfg["paths"]["raw_dir"] / "electrodes.json").read_text())))
    used = load_table(cfg)
    ion = cfg["data"]["working_ion"]

    with MPRester(key, use_document_model=False) as mpr:
        live_v = mpr.get_database_version()
        print(f"Pinned MP version: {pinned}   |   live MP version: {live_v}   |   mp-api {_mpv()}")
        live = with_key(fetch_live(mpr, ion))

    snap = ROOT / "data" / "db_check" / f"electrodes_{live_v}.json"
    snap.parent.mkdir(parents=True, exist_ok=True)
    live.to_json(snap, orient="records")

    d_raw = diff(raw, live)
    used_ids = set(used["battery_id"].astype(str))
    d_used = {k: ([i for i in v if i in used_ids] if isinstance(v, list) else v) for k, v in diff(
        raw[raw["battery_id"].astype(str).isin(used_ids)], live).items()}
    new_ids = set(live["battery_id"].astype(str)) - set(raw["battery_id"].astype(str))
    v = pd.to_numeric(live.set_index("battery_id").loc[list(new_ids), "average_voltage"]) if new_ids else pd.Series(dtype=float)
    vmin, vmax = cfg["data"]["voltage_min"], cfg["data"]["voltage_max"]
    n_new_in_range = int(((v >= vmin) & (v <= vmax)).sum())

    n_bad = sum(len(d_used[k]) for k in ("missing_in_live", "voltage_changed", "structure_ids_changed"))
    if n_bad == 0:
        verdict = (f"IDENTICAL: all {len(used_ids)} electrodes used in this project have the same "
                   f"voltage and structure ids in {live_v} as in {pinned}. Results hold for the latest "
                   f"database; state both versions in the thesis.")
    else:
        verdict = (f"CHANGED: {n_bad} of {len(used_ids)} used electrodes differ in {live_v}. Do NOT re-split "
                   f"or re-fetch. Keep {pinned} as the primary result and report the changed electrodes "
                   f"as a sensitivity check (evaluate trained models on them).")
    out = {
        "checked_at": datetime.now().isoformat(timespec="seconds"),
        "pinned_version": pinned, "live_version": live_v, "mp_api_version": _mpv(),
        "n_raw_pinned": int(len(raw)), "n_live": int(len(live)), "n_used": len(used_ids),
        "new_in_live_total": len(new_ids), "new_in_live_voltage_in_range": n_new_in_range,
        "all_raw": {k: (len(v) if isinstance(v, list) else v) for k, v in d_raw.items()},
        "used_electrodes": {k: (len(v) if isinstance(v, list) else v) for k, v in d_used.items()},
        "used_electrodes_changed_ids": {k: v for k, v in d_used.items() if isinstance(v, list) and v},
        "verdict": verdict,
    }
    rp = cfg["paths"]["results_dir"] / "db_version_check.json"
    rp.write_text(json.dumps(out, indent=2))
    print(json.dumps({k: v for k, v in out.items() if k != "used_electrodes_changed_ids"}, indent=2))
    print(f"\n{verdict}\nSaved -> {rp.relative_to(ROOT)}")


if __name__ == "__main__":
    main()

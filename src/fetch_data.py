"""PHASE 1 - Steps 1.1 and 1.3: download from the Materials Project. Run ONCE.

Outputs
  data/raw/electrodes.json        every Li insertion electrode doc, untouched
  data/raw/fetch_meta.json        database version, mp-api version, timestamp
  data/structures/{mp_id}.json    pymatgen Structure dict for every charged + discharged material

Usage
  python src/fetch_data.py            # needs MP_API_KEY in .env
  python src/fetch_data.py --structures-only   # resume structure download
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, load_config, load_env  # noqa: E402

ELECTRODE_FIELDS = [
    "battery_formula", "working_ion", "num_steps", "framework_formula",
    "formula_charge", "formula_discharge", "formula_anonymous", "chemsys", "elements",
    "average_voltage", "max_voltage_step", "capacity_grav", "capacity_vol",
    "energy_grav", "energy_vol", "fracA_charge", "fracA_discharge",
    "stability_charge", "stability_discharge", "max_delta_volume",
    "id_charge", "id_discharge", "warnings",
]


def electrode_endpoint(mpr):
    # mp-api moved this endpoint between versions
    if hasattr(mpr, "materials") and hasattr(mpr.materials, "insertion_electrodes"):
        return mpr.materials.insertion_electrodes
    return mpr.insertion_electrodes


def fetch_electrodes(mpr, working_ion: str) -> list[dict]:
    ep = electrode_endpoint(mpr)
    try:
        docs = ep.search(working_ion=working_ion, fields=ELECTRODE_FIELDS)
    except Exception as e:  # a field name unknown to this mp-api version
        print(f"  field-restricted query failed ({e}); retrying with all fields")
        docs = ep.search(working_ion=working_ion)
    out = []
    for d in docs:
        if not isinstance(d, dict):
            d = d.model_dump() if hasattr(d, "model_dump") else d.dict()
        # battery_id is no longer served by the API; clean_data.py builds it from the id pair
        out.append({k: d.get(k) for k in ELECTRODE_FIELDS})
    return out


def fetch_structures(mpr, ids: list[str], out_dir: Path, chunk: int = 500) -> list[str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    todo = [i for i in ids if not (out_dir / f"{i}.json").exists()]
    print(f"  {len(ids)} structures needed, {len(ids) - len(todo)} cached, {len(todo)} to download")
    for start in range(0, len(todo), chunk):
        batch = todo[start:start + chunk]
        docs = mpr.materials.summary.search(material_ids=batch, fields=["material_id", "structure"])
        for d in docs:
            if not isinstance(d, dict):
                d = d.model_dump() if hasattr(d, "model_dump") else d.dict()
            s = d["structure"]
            if not isinstance(s, dict):
                s = s.as_dict()
            with open(out_dir / f"{d['material_id']}.json", "w") as f:
                json.dump(s, f)
        print(f"    {min(start + chunk, len(todo))}/{len(todo)}")
    missing = [i for i in ids if not (out_dir / f"{i}.json").exists()]
    if missing:
        print(f"  WARNING: {len(missing)} structures unavailable (deprecated ids?). "
              f"clean_data.py will drop those electrodes and log it.")
    return missing


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--structures-only", action="store_true")
    args = ap.parse_args()
    cfg = load_config(args.config)
    load_env()
    key = os.environ.get("MP_API_KEY")
    if not key or key == "your_key_here":
        sys.exit("MP_API_KEY not set. Copy .env.example to .env and paste your key.")

    from mp_api.client import MPRester
    import mp_api

    raw_dir = cfg["paths"]["raw_dir"]
    raw_dir.mkdir(parents=True, exist_ok=True)
    raw_file = raw_dir / "electrodes.json"

    with MPRester(key, use_document_model=False) as mpr:
        if not args.structures_only:
            if raw_file.exists():
                sys.exit(f"{raw_file} already exists. Raw data is fetched once and never "
                         f"overwritten. Delete it deliberately if you really mean to re-fetch.")
            print(f"[1.1] Fetching insertion electrodes, working_ion={cfg['data']['working_ion']}")
            docs = fetch_electrodes(mpr, cfg["data"]["working_ion"])
            with open(raw_file, "w") as f:
                json.dump(docs, f, default=str)
            db_version = getattr(mpr, "db_version", None)
            if not db_version:
                try:
                    db_version = mpr.get_database_version()
                except Exception:
                    db_version = "unknown"
            meta = {
                "fetched_at": datetime.now().isoformat(timespec="seconds"),
                "mp_database_version": db_version,
                "mp_api_version": getattr(mp_api, "__version__", "unknown"),
                "working_ion": cfg["data"]["working_ion"],
                "n_electrodes": len(docs),
            }
            with open(raw_dir / "fetch_meta.json", "w") as f:
                json.dump(meta, f, indent=2)
            print(f"  saved {len(docs)} electrodes -> {raw_file.relative_to(ROOT)}")
            print(f"  MP database version: {db_version}   <- record this in your thesis")
        else:
            with open(raw_file) as f:
                docs = json.load(f)

        ids = sorted({str(d[k]) for d in docs for k in ("id_charge", "id_discharge") if d.get(k)})
        print("[1.3] Fetching structures for charged + discharged materials")
        fetch_structures(mpr, ids, cfg["paths"]["structures_dir"])
    print("Done. Next: python src/clean_data.py")


if __name__ == "__main__":
    main()

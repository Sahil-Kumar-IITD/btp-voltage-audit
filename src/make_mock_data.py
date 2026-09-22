"""SMOKE TEST ONLY: fabricate a small fake electrode dataset in the same format fetch_data.py
writes, so the whole pipeline can be tested offline (no API key, no internet).

The structures are random and the voltages synthetic. Numbers produced from this data
MEAN NOTHING. It exists to prove the code runs end-to-end.

Usage   python src/make_mock_data.py --config configs/smoke.yaml
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from pymatgen.core import Composition, Lattice, Structure

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import load_config  # noqa: E402

TM_BASE_V = {"Fe": 3.0, "V": 2.8, "Ti": 1.8, "Cr": 3.4, "Cu": 2.9, "Mo": 2.3, "Nb": 1.7,
             "W": 2.1, "Mn": 3.8, "Ni": 3.9, "Co": 4.0}
ANION_DV = {"O": 0.3, "S": -0.6, "F": 0.8}


def random_structure(comp: Composition, rng) -> Structure:
    species = [str(el) for el, n in comp.items() for _ in range(int(n))]
    a = 2.6 * len(species) ** (1 / 3) + 1.0
    lat = Lattice.cubic(a)
    coords = []
    for _ in species:
        for _try in range(200):
            c = rng.random(3)
            if all(lat.get_distance_and_image(c, o)[0] > 1.6 for o in coords):
                break
        coords.append(c)
    return Structure(lat, species, coords)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/smoke.yaml")
    args = ap.parse_args()
    cfg = load_config(args.config)
    rng = np.random.default_rng(0)
    raw, sdir = cfg["paths"]["raw_dir"], cfg["paths"]["structures_dir"]
    raw.mkdir(parents=True, exist_ok=True)
    sdir.mkdir(parents=True, exist_ok=True)

    docs, charged_ids, k = [], {}, 0
    for tm, base in TM_BASE_V.items():
        for li in (1, 2):
            for b in (1, 2):
                for x, dv in ANION_DV.items():
                    for c in (2, 3):
                        for poly in range(int(rng.integers(1, 3))):  # 1-2 polymorphs per formula
                            k += 1
                            f_dis = f"Li{li}{tm}{b}{x}{c}"
                            f_chg = f"{tm}{b}{x}{c}"
                            id_d = f"mock-d{k}"
                            key = (f_chg, poly)
                            if key not in charged_ids:
                                charged_ids[key] = f"mock-c{len(charged_ids) + 1}"
                                s = random_structure(Composition(f_chg), rng)
                                (sdir / f"{charged_ids[key]}.json").write_text(json.dumps(s.as_dict()))
                            s = random_structure(Composition(f_dis), rng)
                            (sdir / f"{id_d}.json").write_text(json.dumps(s.as_dict()))
                            v = base + dv + 0.15 * li - 0.1 * b + 0.2 * poly + rng.normal(0, 0.15)
                            docs.append({
                                "battery_id": f"{id_d}_Li", "working_ion": "Li", "num_steps": 1,
                                "formula_charge": f_chg, "formula_discharge": f_dis,
                                "average_voltage": float(v),
                                "capacity_grav": float(rng.uniform(80, 300)),
                                "capacity_vol": float(rng.uniform(300, 1000)),
                                "max_delta_volume": float(rng.uniform(0, 0.2)),
                                "stability_charge": float(rng.uniform(0, 0.2)),
                                "stability_discharge": float(rng.uniform(0, 0.2)),
                                "id_charge": charged_ids[key], "id_discharge": id_d,
                            })
    # a few junk rows so every cleaning rule gets exercised
    docs.append({**docs[0], "battery_id": "junk-highV", "average_voltage": 9.5})
    docs.append({**docs[1], "battery_id": "junk-missing", "id_discharge": "mock-missing"})
    docs.append({**docs[2], "battery_id": "zz-dup"})
    (raw / "electrodes.json").write_text(json.dumps(docs))
    print(f"mock: {len(docs)} electrodes, {len(list(sdir.glob('*.json')))} structures -> {raw.parent}")


if __name__ == "__main__":
    main()

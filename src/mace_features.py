"""PHASE 7 - Step 7.1: run the MACE-MP-0 foundation potential once on every structure and cache it.

For every charged and discharged structure (5,330 for the full dataset) this stores:
  e       total energy (eV) from MACE-MP-0
  desc    mean-pooled invariant node descriptors (256 numbers for the 'medium' model)
  natoms  number of atoms
plus the Li-metal reference mu_Li (eV/atom, bcc Li relaxed with MACE) needed by the voltage equation.

Single-point (default): energies on the DFT-relaxed Materials Project geometries. Fast (~10 min on T4).
--relax: relax atoms + cell with MACE first (FIRE, fmax 0.05 eV/A). Slower (~1-2 h); separate cache.

IMPORTANT for the thesis: MACE-MP-0 was trained on MPtrj (Materials Project relaxation trajectories,
the Materials Project 2022.9 release), which very likely contains most of these structures, including the Mn/Ni/Co ones.
M4/M5 results therefore are NOT a clean out-of-distribution test - report them as such.

Output  data/features/mace_<model>_<sp|relax>.pt   (resumable: rerun the same command after a disconnect)
Usage   python src/mace_features.py [--model medium] [--relax]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, load_config, load_table  # noqa: E402


def cache_path(cfg: dict, model: str, relax: bool) -> Path:
    return cfg["paths"]["features_dir"] / f"mace_{model}_{'relax' if relax else 'sp'}.pt"


def load_cache(cfg: dict, model: str = "medium", relax: bool = False) -> dict:
    p = cache_path(cfg, model, relax)
    if not p.exists():
        sys.exit(f"{p} missing - run: python src/mace_features.py --model {model}{' --relax' if relax else ''}")
    return torch.load(p, weights_only=False)


def get_calc(model: str, dtype: str, device: str):
    from mace.calculators import mace_mp
    return mace_mp(model=model, device=device, default_dtype=dtype)


def relax_atoms(atoms, fmax: float, steps: int):
    from ase.optimize import FIRE
    try:
        from ase.filters import FrechetCellFilter as CellFilter
    except ImportError:  # older ASE
        from ase.constraints import ExpCellFilter as CellFilter
    opt = FIRE(CellFilter(atoms), logfile=None)
    opt.run(fmax=fmax, steps=steps)
    return atoms


def li_reference(calc, fmax: float = 0.01) -> float:
    from ase.build import bulk
    li = bulk("Li", "bcc", a=3.44, cubic=True)
    li.calc = calc
    relax_atoms(li, fmax, 500)
    return float(li.get_potential_energy() / len(li))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--model", default="medium", help="MACE-MP-0 size: small | medium | large")
    ap.add_argument("--dtype", default="float32", choices=["float32", "float64"])
    ap.add_argument("--relax", action="store_true")
    ap.add_argument("--fmax", type=float, default=0.05)
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--save-every", type=int, default=250)
    args = ap.parse_args()
    cfg = load_config(args.config)
    df = load_table(cfg)
    from pymatgen.core import Structure
    from pymatgen.io.ase import AseAtomsAdaptor

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    calc = get_calc(args.model, "float64" if args.relax else args.dtype, dev)
    out = cache_path(cfg, args.model, args.relax)
    out.parent.mkdir(parents=True, exist_ok=True)
    cache = torch.load(out, weights_only=False) if out.exists() else {"e": {}, "desc": {}, "natoms": {}, "meta": {}}
    if "mu_li" not in cache["meta"]:
        cache["meta"].update({"model": f"MACE-MP-0 {args.model}", "dtype": "float64" if args.relax else args.dtype,
                              "relax": args.relax, "fmax": args.fmax if args.relax else None,
                              "mu_li": li_reference(calc),
                              "note": "MACE-MP-0 trained on MPtrj (Materials Project 2022.9); structures likely seen in pretraining"})
    print(f"[7.1] {cache['meta']['model']} on {dev} | {'relaxed' if args.relax else 'single-point'} | "
          f"mu_Li = {cache['meta']['mu_li']:.4f} eV/atom")

    ids = sorted(set(df["id_charge"]) | set(df["id_discharge"]))
    todo = [i for i in ids if i not in cache["e"]]
    print(f"  {len(ids)} structures, {len(ids) - len(todo)} cached, computing {len(todo)}")
    t0, failed = time.time(), []
    for n, mp_id in enumerate(todo, 1):
        try:
            with open(cfg["paths"]["structures_dir"] / f"{mp_id}.json") as f:
                atoms = AseAtomsAdaptor.get_atoms(Structure.from_dict(json.load(f)))
            atoms.calc = calc
            if args.relax:
                relax_atoms(atoms, args.fmax, args.steps)
            cache["e"][mp_id] = float(atoms.get_potential_energy())
            d = np.asarray(calc.get_descriptors(atoms, invariants_only=True))
            cache["desc"][mp_id] = torch.tensor(d.mean(axis=0), dtype=torch.float32)
            cache["natoms"][mp_id] = len(atoms)
        except Exception as e:  # keep going; report at the end
            failed.append((mp_id, str(e)[:80]))
        if n % args.save_every == 0 or n == len(todo):
            torch.save(cache, out)
            rate = n / (time.time() - t0)
            print(f"  {n}/{len(todo)}  ({rate:.1f} structures/s, ~{(len(todo) - n) / rate / 60:.0f} min left)")
    torch.save(cache, out)
    print(f"  saved -> {out.relative_to(ROOT)}  |  descriptor dim {next(iter(cache['desc'].values())).numel()}")
    if failed:
        print(f"  WARNING: {len(failed)} structures failed, e.g. {failed[:3]}")
    print("Next: python src/mace_zeroshot.py")


if __name__ == "__main__":
    main()

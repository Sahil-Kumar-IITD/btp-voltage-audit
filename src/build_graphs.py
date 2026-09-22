"""PHASE 4 - Step 4.1: crystal structure -> graph, computed once and cached.

Graph (CGCNN convention):
  nodes  = atoms, feature = atomic number Z (embedded by the model)
  edges  = the `max_neighbors` nearest neighbours within `cutoff` Angstrom,
           INCLUDING periodic images (multigraph: one atom can bond to several images of another)
  edge feature = interatomic distance (the model Gaussian-expands it)

Graphs are built for BOTH the charged and the discharged structure of every electrode,
so Phase 5's Siamese model can reuse this cache unchanged.

Output  data/graphs/graphs_c{cutoff}_n{k}.pt   dict: mp_id -> {"z", "edge_index", "dist"}
Usage   python src/build_graphs.py
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from pymatgen.core import Structure

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, load_config, load_table  # noqa: E402


def graph_path(cfg: dict) -> Path:
    g = cfg["graph"]
    return cfg["paths"]["graphs_dir"] / f"graphs_c{g['cutoff']}_n{g['max_neighbors']}.pt"


def structure_to_graph(s: Structure, cutoff: float, k: int) -> dict:
    center, nbr, _images, dist = s.get_neighbor_list(r=cutoff)
    # keep the k nearest neighbours of each centre atom
    order = np.lexsort((dist, center))
    center, nbr, dist = center[order], nbr[order], dist[order]
    _, first, counts = np.unique(center, return_index=True, return_counts=True)
    rank = np.arange(len(center)) - np.repeat(first, counts)
    keep = rank < k
    center, nbr, dist = center[keep], nbr[keep], dist[keep]
    return {
        "z": torch.tensor([site.specie.Z for site in s], dtype=torch.long),
        # messages flow neighbour (row 0) -> centre (row 1)
        "edge_index": torch.tensor(np.stack([nbr, center]), dtype=torch.long),
        "dist": torch.tensor(dist, dtype=torch.float32),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    df = load_table(cfg)
    out = graph_path(cfg)
    graphs = torch.load(out) if out.exists() else {}
    ids = sorted(set(df["id_charge"]) | set(df["id_discharge"]))
    todo = [i for i in ids if i not in graphs]
    cutoff, k = cfg["graph"]["cutoff"], cfg["graph"]["max_neighbors"]
    print(f"[4.1] {len(ids)} structures, {len(graphs)} cached, building {len(todo)} "
          f"(cutoff {cutoff} A, k={k})")
    isolated = 0
    for n, mp_id in enumerate(todo, 1):
        with open(cfg["paths"]["structures_dir"] / f"{mp_id}.json") as f:
            s = Structure.from_dict(json.load(f))
        g = structure_to_graph(s, cutoff, k)
        isolated += int(len(g["z"]) - torch.unique(g["edge_index"][1]).numel())
        graphs[mp_id] = g
        if n % 500 == 0:
            print(f"  {n}/{len(todo)}")
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(graphs, out)
    edges = [g["edge_index"].shape[1] / len(g["z"]) for g in graphs.values()]
    print(f"  saved -> {out.relative_to(ROOT)}  |  mean edges/atom {np.mean(edges):.1f}  |  "
          f"atoms with no neighbour: {isolated}")
    print("Next: python src/train_cgcnn.py --overfit 50")


if __name__ == "__main__":
    main()

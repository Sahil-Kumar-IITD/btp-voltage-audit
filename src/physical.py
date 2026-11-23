"""PHASE 6 - M2b / M3b: CGCNN with PHYSICAL atom features instead of a learned embedding.

Why (RQ3 mechanism): M2 and M3 start every atom from nn.Embedding(119, 64) - one free vector per
element, learned only from training data. Under the OOD protocol Mn, Ni and Co never occur in
training, so their rows receive zero gradient and stay at random initialisation (verified by
src/embedding_audit.py). The model is then reading random noise for exactly the withheld
chemistries. The composition model M1 does not have this problem: it describes every element by
physical properties (Magpie), which are defined for unseen elements too.

M2b replaces the embedding with a FIXED table of the same 22 Magpie elemental properties M1 uses,
standardised, followed by ONE shared Linear(22 -> 64). No parameter belongs to a single element,
so an unseen element is placed by its physics (electronegativity, row, column, valence, radius...).
Everything else - convolutions, pooling, head, training protocol - is identical to M2 (and M3b to M3).

Table: data/features/atom_features_magpie.pt  (built once by build_atom_table(); needs matminer)
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from cgcnn import CGCNNRegressor
from siamese import SiameseCGCNN

MAGPIE_PROPS = [
    "Number", "MendeleevNumber", "AtomicWeight", "MeltingT", "Column", "Row", "CovalentRadius",
    "Electronegativity", "NsValence", "NpValence", "NdValence", "NfValence", "NValence",
    "NsUnfilled", "NpUnfilled", "NdUnfilled", "NfUnfilled", "NUnfilled", "GSvolume_pa",
    "GSbandgap", "GSmagmom", "SpaceGroupNumber",
]
MAX_Z = 118


def table_path(cfg: dict) -> Path:
    return cfg["paths"]["features_dir"] / "atom_features_magpie.pt"


def build_atom_table(cfg: dict) -> torch.Tensor:
    """(119, 22) standardised Magpie properties; row 0 and undefined elements = 0 (the mean)."""
    path = table_path(cfg)
    if path.exists():
        return torch.load(path)
    from matminer.utils.data import MagpieData
    from pymatgen.core import Element
    md = MagpieData()
    raw = np.full((MAX_Z + 1, len(MAGPIE_PROPS)), np.nan)
    for z in range(1, MAX_Z + 1):
        try:
            el = Element.from_Z(z)
        except Exception:
            continue
        for j, p in enumerate(MAGPIE_PROPS):
            try:
                v = md.get_elemental_property(el, p)
                raw[z, j] = float(v) if v is not None else np.nan
            except Exception:
                pass
    mu, sd = np.nanmean(raw[1:], axis=0), np.nanstd(raw[1:], axis=0)
    sd[~np.isfinite(sd) | (sd == 0)] = 1.0
    std = np.nan_to_num((raw - mu) / sd, nan=0.0)
    std[0] = 0.0
    t = torch.tensor(std, dtype=torch.float32)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(t, path)
    return t


class PhysicalAtomFeatures(nn.Module):
    """Drop-in replacement for nn.Embedding: z -> Linear(fixed physical descriptors of z)."""

    def __init__(self, table: torch.Tensor, out_dim: int):
        super().__init__()
        self.register_buffer("table", table.clone())
        self.proj = nn.Linear(table.shape[1], out_dim)

    def forward(self, z):
        return self.proj(self.table[z])


class PhysCGCNNRegressor(CGCNNRegressor):
    """M2b: M2 with physical atom features."""

    def __init__(self, table, atom_fea_len=64, n_conv=3, h_fea_len=128, n_gaussians=40, cutoff=8.0):
        super().__init__(atom_fea_len, n_conv, h_fea_len, n_gaussians, cutoff)
        self.encoder.embed = PhysicalAtomFeatures(table, atom_fea_len)


class PhysSiameseCGCNN(SiameseCGCNN):
    """M3b: M3 with physical atom features."""

    def __init__(self, table, atom_fea_len=64, n_conv=3, h_fea_len=128, n_gaussians=40, cutoff=8.0,
                 combine: str = "concat_diff"):
        super().__init__(atom_fea_len, n_conv, h_fea_len, n_gaussians, cutoff, combine)
        self.encoder.embed = PhysicalAtomFeatures(table, atom_fea_len)

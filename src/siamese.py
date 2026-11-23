"""PHASE 5 - M3: Siamese CGCNN for a PAIRED-STRUCTURE target.

Why: average voltage is defined by TWO structures (Aydinol-Ceder):
    V = -[ E(Li_x2 H) - E(Li_x1 H) - (x2 - x1) E(Li) ] / [ (x2 - x1) e ]
M2 sees only the discharged structure, so it must guess the charged one. M3 encodes BOTH
with ONE shared CGCNNEncoder (identical weights, imported unchanged from cgcnn.py) and
regresses voltage from the pair. This answers RQ4: does encoding both structures help?

Combination modes (--combine):
  concat_diff (default)  head( [h_dis, h_chg, h_dis - h_chg] )   most expressive
  diff                   head( h_dis - h_chg )                     mirrors the energy-difference
                                                                    form of the voltage equation
Shared BatchNorm statistics: the charged and discharged graphs of a mini-batch are stacked
into ONE GraphBatch and encoded in a single pass, so both sides are normalised with the
same batch statistics (encoding them in two calls would give each side its own BN stats).
"""
from __future__ import annotations

import torch
import torch.nn as nn

from cgcnn import CGCNNEncoder, GraphBatch, collate_graphs

COMBINE_MODES = ("concat_diff", "diff")


class PairDataset(torch.utils.data.Dataset):
    """One sample = (charged graph, discharged graph, standardised voltage)."""

    def __init__(self, rows, graphs: dict, y_mean=0.0, y_std=1.0):
        self.chg = list(rows["id_charge"])
        self.dis = list(rows["id_discharge"])
        self.ids = list(rows["battery_id"])
        self.y = torch.tensor((rows["average_voltage"].to_numpy() - y_mean) / y_std,
                              dtype=torch.float32)
        missing = [k for k in set(self.chg) | set(self.dis) if k not in graphs]
        if missing:
            raise KeyError(f"{len(missing)} structures have no graph (e.g. {missing[:3]}). "
                           f"Run src/build_graphs.py - it builds charged AND discharged graphs.")
        self.graphs = graphs

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return self.graphs[self.chg[i]], self.graphs[self.dis[i]], self.y[i]


def collate_pairs(samples):
    """Stack [discharged_0..B-1, charged_0..B-1] into one GraphBatch of 2B crystals."""
    chg, dis, ys = zip(*samples)
    return collate_graphs(list(dis) + list(chg)), torch.stack(ys)


class SiameseCGCNN(nn.Module):
    """M3: shared CGCNN encoder on both structures -> scalar (standardised voltage)."""

    def __init__(self, atom_fea_len=64, n_conv=3, h_fea_len=128, n_gaussians=40, cutoff=8.0,
                 combine: str = "concat_diff"):
        super().__init__()
        if combine not in COMBINE_MODES:
            raise ValueError(f"combine must be one of {COMBINE_MODES}")
        self.combine = combine
        self.encoder = CGCNNEncoder(atom_fea_len, n_conv, n_gaussians, cutoff)
        d_in = 3 * atom_fea_len if combine == "concat_diff" else atom_fea_len
        self.head = nn.Sequential(nn.Linear(d_in, h_fea_len), nn.Softplus(),
                                  nn.Linear(h_fea_len, 1))

    def encode_pair(self, g: GraphBatch):
        h = self.encoder(g)                    # (2B, d)
        b = g.n_graphs // 2
        return h[:b], h[b:]                    # h_dis, h_chg

    def forward(self, g: GraphBatch):
        h_dis, h_chg = self.encode_pair(g)
        if self.combine == "concat_diff":
            z = torch.cat([h_dis, h_chg, h_dis - h_chg], dim=1)
        else:
            z = h_dis - h_chg
        return self.head(z).squeeze(-1)

"""CGCNN (Xie & Grossman, PRL 2018) in pure PyTorch - no DGL / PyG dependency.

The ENCODER (structure -> crystal vector) is a separate module so Phase 5's Siamese
model can apply the same weights to the charged and the discharged structure.

Convolution (Xie & Grossman eq. 5):
    z_ij  = [v_i || v_j || e_ij]
    v_i' = softplus( v_i + BN( sum_j  sigmoid(z_ij W_f + b_f) * softplus(z_ij W_s + b_s) ) )
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


# --------------------------------------------------------------------------- batching
@dataclass
class GraphBatch:
    z: torch.Tensor           # (N_atoms,)
    edge_index: torch.Tensor  # (2, N_edges)  row0 = neighbour, row1 = centre
    dist: torch.Tensor        # (N_edges,)
    batch: torch.Tensor       # (N_atoms,)  crystal index of each atom
    n_graphs: int

    def to(self, device):
        return GraphBatch(self.z.to(device), self.edge_index.to(device), self.dist.to(device),
                          self.batch.to(device), self.n_graphs)


def collate_graphs(graphs: list[dict]) -> GraphBatch:
    z, ei, d, b = [], [], [], []
    offset = 0
    for i, g in enumerate(graphs):
        n = len(g["z"])
        z.append(g["z"])
        ei.append(g["edge_index"] + offset)
        d.append(g["dist"])
        b.append(torch.full((n,), i, dtype=torch.long))
        offset += n
    return GraphBatch(torch.cat(z), torch.cat(ei, 1), torch.cat(d), torch.cat(b), len(graphs))


class ElectrodeDataset(torch.utils.data.Dataset):
    """One sample = (graph of one structure, target). `side` picks charged/discharged."""

    def __init__(self, rows, graphs: dict, side: str = "discharge", y_mean=0.0, y_std=1.0):
        self.keys = list(rows[f"id_{side}"])
        self.ids = list(rows["battery_id"])
        self.y = torch.tensor(((rows["average_voltage"].to_numpy() - y_mean) / y_std),
                              dtype=torch.float32)
        self.graphs = graphs

    def __len__(self):
        return len(self.keys)

    def __getitem__(self, i):
        return self.graphs[self.keys[i]], self.y[i]


def collate(samples):
    gs, ys = zip(*samples)
    return collate_graphs(list(gs)), torch.stack(ys)


# --------------------------------------------------------------------------- model
class GaussianExpansion(nn.Module):
    def __init__(self, d_min=0.0, d_max=8.0, n=40):
        super().__init__()
        self.register_buffer("mu", torch.linspace(d_min, d_max, n))
        self.width = (d_max - d_min) / (n - 1)

    def forward(self, d):
        return torch.exp(-((d.unsqueeze(-1) - self.mu) ** 2) / self.width ** 2)


class ConvLayer(nn.Module):
    def __init__(self, atom_len: int, edge_len: int):
        super().__init__()
        self.fc = nn.Linear(2 * atom_len + edge_len, 2 * atom_len)
        self.bn_edge = nn.BatchNorm1d(2 * atom_len)
        self.bn_node = nn.BatchNorm1d(atom_len)

    def forward(self, x, edge_index, e):
        src, dst = edge_index
        z = self.bn_edge(self.fc(torch.cat([x[dst], x[src], e], dim=1)))
        gate, core = z.chunk(2, dim=1)
        msg = torch.sigmoid(gate) * F.softplus(core)
        agg = torch.zeros_like(x).index_add_(0, dst, msg)
        return F.softplus(x + self.bn_node(agg))


class CGCNNEncoder(nn.Module):
    """Structure graph -> fixed-length crystal vector (mean-pooled atom features)."""

    def __init__(self, atom_fea_len=64, n_conv=3, n_gaussians=40, cutoff=8.0):
        super().__init__()
        self.embed = nn.Embedding(119, atom_fea_len)
        self.rbf = GaussianExpansion(0.0, cutoff, n_gaussians)
        self.convs = nn.ModuleList(ConvLayer(atom_fea_len, n_gaussians) for _ in range(n_conv))
        self.out_dim = atom_fea_len

    def forward(self, g: GraphBatch):
        x = self.embed(g.z)
        e = self.rbf(g.dist)
        for conv in self.convs:
            x = conv(x, g.edge_index, e)
        pooled = torch.zeros(g.n_graphs, x.shape[1], device=x.device).index_add_(0, g.batch, x)
        counts = torch.bincount(g.batch, minlength=g.n_graphs).clamp(min=1).unsqueeze(1)
        return pooled / counts


class CGCNNRegressor(nn.Module):
    """M2: single-structure CGCNN -> scalar (standardised voltage)."""

    def __init__(self, atom_fea_len=64, n_conv=3, h_fea_len=128, n_gaussians=40, cutoff=8.0):
        super().__init__()
        self.encoder = CGCNNEncoder(atom_fea_len, n_conv, n_gaussians, cutoff)
        self.head = nn.Sequential(nn.Linear(atom_fea_len, h_fea_len), nn.Softplus(),
                                  nn.Linear(h_fea_len, 1))

    def forward(self, g: GraphBatch):
        return self.head(self.encoder(g)).squeeze(-1)

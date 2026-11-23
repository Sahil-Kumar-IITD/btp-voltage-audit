"""PHASE 6 diagnostic: were the Mn/Ni/Co atom embeddings ever trained?

M2 / M3 start each atom from a learned vector nn.Embedding(119, 64). An element that never occurs
in the training structures gets exactly zero gradient; with AdamW and weight_decay = 0 its row then
never moves. This script proves it directly for the OOD (Mn/Ni/Co) checkpoints:

  1. rebuild the model's random initialisation (same seed, same construction order as training),
  2. compare each element's trained embedding row with its initial row,
  3. report whether elements absent from training are BIT-IDENTICAL to initialisation.

Sanity check built in: elements that ARE in training must have moved; if they did not, the
initialisation was not reproduced and the script says so instead of drawing a conclusion.

Runs on CPU in seconds. Usage:
    python src/embedding_audit.py                     # M2_cgcnn and M3_siamese_cgcnn, OOD splits
Output: results/embedding_audit.md
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from pymatgen.core import Element

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_graphs import graph_path  # noqa: E402
from common import ROOT, list_splits, load_config, load_split, load_table, set_seed, subset  # noqa: E402

SHOW = ["Li", "O", "P", "Fe", "V", "Mn", "Ni", "Co"]


def init_model(cfg, model_name, ck):
    if model_name.startswith("M3"):
        from train_siamese import make_model
        return make_model(cfg, ck.get("combine", "concat_diff"))
    from train_cgcnn import make_model
    return make_model(cfg)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--models", default="M2_cgcnn,M3_siamese_cgcnn")
    ap.add_argument("--scheme", default="ood_mnnico")
    args = ap.parse_args()
    cfg = load_config(args.config)
    df = load_table(cfg)
    graphs = torch.load(graph_path(cfg))
    rdir = cfg["paths"]["results_dir"]
    ood = cfg["splits"]["ood_elements"]
    L = ["# Embedding audit — were the withheld elements ever learned?", "",
         "‖ΔW‖ = L2 distance between an element's trained embedding row and its random initial row "
         "(same seed). 0 means the vector was never updated.", ""]
    any_done = False
    for model_name in args.models.split(","):
        cdir = rdir / "checkpoints" / model_name
        rows_out = []
        for sname in list_splits(cfg, args.scheme):
            p = cdir / f"{sname}.pt"
            if not p.exists():
                continue
            ck = torch.load(p, map_location="cpu", weights_only=False)
            split = load_split(cfg, sname, df)
            set_seed(split["seed"])
            m0 = init_model(cfg, model_name, ck)
            w0 = m0.encoder.embed.weight.detach()
            w1 = ck["state_dict"]["encoder.embed.weight"].float()
            tr = subset(df, split["train"])
            sides = ("id_charge", "id_discharge") if model_name.startswith("M3") else ("id_discharge",)
            seen = {int(z) for s in sides for k in tr[s] for z in graphs[k]["z"].tolist()}
            d = (w1 - w0).norm(dim=1).numpy()
            seen_moved = float(min(d[z] for z in seen))
            unseen_all = [z for z in range(1, 119) if z not in seen]
            unseen_max = float(max(d[z] for z in unseen_all))
            rows_out.append((sname, d, seen, seen_moved, unseen_max))
        if not rows_out:
            L += [f"## {model_name}", "", f"_No {args.scheme} checkpoints found in {cdir.relative_to(ROOT)} — skipped._", ""]
            continue
        any_done = True
        L += [f"## {model_name}", "",
              "| Split | " + " | ".join(SHOW) + " | min ‖ΔW‖ (seen) | max ‖ΔW‖ (unseen) |",
              "|---|" + "---|" * (len(SHOW) + 2)]
        verdict_ok = True
        for sname, d, seen, smin, umax in rows_out:
            cells = []
            for sym in SHOW:
                z = Element(sym).Z
                cells.append(f"{d[z]:.3g}{'' if z in seen else ' (unseen)'}")
            L.append(f"| {sname} | " + " | ".join(cells) + f" | {smin:.3g} | {umax:.3g} |")
            verdict_ok &= (umax == 0.0 and smin > 0)
        reproduced = all(smin > 0 for _, _, _, smin, _ in rows_out)
        L.append("")
        if not reproduced:
            L.append("**Initialisation NOT reproduced** (seen elements show zero change) — no conclusion drawn.")
        elif verdict_ok:
            L.append(f"**Verdict:** in every {args.scheme} model, all elements absent from training "
                     f"(including {', '.join(ood)}) have embeddings **bit-identical to their random "
                     f"initialisation** (‖ΔW‖ = 0), while every element present in training moved. "
                     f"At test time the model reads untrained random vectors for exactly the withheld chemistries.")
        else:
            L.append("**Verdict:** some unseen-element rows changed — check weight_decay / optimiser settings.")
        L.append("")
    if not any_done:
        sys.exit("No checkpoints found. Run train_cgcnn.py / train_siamese.py on the OOD splits first.")
    out = rdir / "embedding_audit.md"
    out.write_text("\n".join(L) + "\n")
    print("\n".join(L))
    print(f"Saved -> {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()

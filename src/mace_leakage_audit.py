"""PHASE 7b: pretraining-leakage audit for MACE-MP-0 (RQ5).

MACE-MP-0 was trained on MPtrj, parsed from the September 2022 (2022.9) Materials Project release.
Its low voltage error could therefore come from having SEEN these structures and their DFT energies.
This script splits the electrodes by whether their structures are in MPtrj and compares errors.

Step 1 - membership (pick one):
  --method mptrj  (default, exact) read ONLY the id column of the official MPtrj parquet
                  (Materials Project S3) and test each material id for membership.
  --method dates  (fallback) first calculation date of each material from the MP API;
                  first calculated after 2022-09-30 => cannot be in MPtrj.
Step 2 - analysis: an electrode is "seen" if both its structures are in MPtrj, "unseen" if neither,
  "mixed" otherwise. For each group: MAE of M5 (zero-shot MACE), M4d, and of reference models that
  MACE pretraining cannot help (M1 composition, M3b GNN), using RANDOM-split test predictions only
  (in-distribution protocol, so chemistry shift does not confound). Bootstrap 95% CIs on
  MAE(unseen) - MAE(seen) per model, and on the difference-in-differences vs the reference models.

Reading: if MACE degrades on unseen electrodes much more than the references do -> memorisation.
         If all models degrade similarly (or none) -> genuine generalisation.

Outputs  data/features/mptrj_membership.csv, results/mace_leakage_audit.md
Usage    python src/mace_leakage_audit.py                 (run on Colab: needs internet)
         python src/mace_leakage_audit.py --method dates  (needs MP_API_KEY in .env)
"""
from __future__ import annotations

import argparse
import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, load_config, load_env, load_table  # noqa: E402

MPTRJ_URL = "https://s3.us-east-1.amazonaws.com/materialsproject-contribs/MPtrj_2022_9/MPtrj-2022.9_full.parquet"
MPTRJ_CUTOFF = pd.Timestamp("2022-09-30", tz="UTC")
ID_RE = re.compile(r"\b(mp-\d+|mvc-\d+)\b")


# --------------------------------------------------------------------------- membership: MPtrj ids
def _open_parquet(src: str):
    import pyarrow.parquet as pq
    if src.startswith("http"):
        try:
            import fsspec  # range requests: reads only the requested column chunks
            return pq.ParquetFile(fsspec.open(src, "rb", block_size=8 * 2 ** 20).open())
        except Exception as e:
            print(f"  streaming read failed ({e}); downloading the whole file instead")
            import urllib.request
            local = Path("/tmp/MPtrj-2022.9_full.parquet")
            if not local.exists():
                urllib.request.urlretrieve(src, local)
            return pq.ParquetFile(local)
    return pq.ParquetFile(src)


def mptrj_material_ids(src: str, column: str | None) -> tuple[set[str], str]:
    pf = _open_parquet(src)
    names = pf.schema_arrow.names
    print(f"  MPtrj parquet: {pf.metadata.num_rows:,} rows | columns: {names}")
    if column is None:
        prefs = [n for n in names if re.search(r"mp_?id|material", n, re.I)] + \
                [n for n in names if re.search(r"identifier|^id$", n, re.I)]
        if not prefs:
            sys.exit(f"No id-like column found in {names}. Rerun with --column <name>.")
        column = prefs[0]
    col = pf.read(columns=[column]).column(0).to_pylist()
    print(f"  using column '{column}', e.g. {col[:3]}")
    # take the LEADING id of each value: 'mp-1234' -> mp-1234, frame id 'mp-1234-0-5' -> mp-1234
    ids = set()
    for v in col:
        m = ID_RE.search(str(v)) if v is not None else None
        if m:
            ids.add(m.group(1))
    return ids, column


# --------------------------------------------------------------------------- membership: dates
def first_seen_dates(mp_ids: list[str]) -> pd.DataFrame:
    load_env()
    from mp_api.client import MPRester
    rows = []
    with MPRester(os.environ["MP_API_KEY"], use_document_model=False) as mpr:
        mats = {}
        for i in range(0, len(mp_ids), 500):
            for d in mpr.materials.search(material_ids=mp_ids[i:i + 500],
                                          fields=["material_id", "created_at", "task_ids"]):
                mats[str(d["material_id"])] = d
        tasks = sorted({str(t) for d in mats.values() for t in (d.get("task_ids") or [])})
        done = {}
        for i in range(0, len(tasks), 500):
            for t in mpr.materials.tasks.search(task_ids=tasks[i:i + 500], fields=["task_id", "completed_at"]):
                done[str(t["task_id"])] = t.get("completed_at")
    for m in mp_ids:
        d = mats.get(m, {})
        ts = pd.to_datetime([done.get(str(t)) for t in (d.get("task_ids") or [])], utc=True, errors="coerce")
        ts = ts[~ts.isna()]
        rows.append({"material_id": m, "created_at": pd.to_datetime(d.get("created_at"), utc=True, errors="coerce"),
                     "first_task": ts.min() if len(ts) else pd.NaT, "n_tasks": len(d.get("task_ids") or [])})
    out = pd.DataFrame(rows)
    out["first_seen"] = out["first_task"].fillna(out["created_at"])
    out["in_mptrj"] = out["first_seen"] <= MPTRJ_CUTOFF
    return out


# --------------------------------------------------------------------------- analysis
def per_electrode_abs_err(rdir: Path, model: str, scheme: str = "random") -> pd.Series:
    files = sorted((rdir / "predictions" / model).glob(f"{scheme}_s*.csv"))
    if not files:
        return pd.Series(dtype=float)
    p = pd.concat(pd.read_csv(f) for f in files)
    return (p["y_pred"] - p["y_true"]).abs().groupby(p["battery_id"]).mean()


def boot_diff(a: np.ndarray, b: np.ndarray, n=4000, seed=0) -> tuple[float, float, float]:
    """MAE(a) - MAE(b) with a bootstrap 95% CI (a, b = absolute errors of two groups)."""
    rng = np.random.default_rng(seed)
    d = [rng.choice(a, len(a)).mean() - rng.choice(b, len(b)).mean() for _ in range(n)]
    return a.mean() - b.mean(), *np.percentile(d, [2.5, 97.5])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--method", choices=["mptrj", "dates"], default="mptrj")
    ap.add_argument("--parquet", default=MPTRJ_URL, help="URL or local path of the MPtrj parquet")
    ap.add_argument("--column", default=None, help="id column in the parquet (auto-detected if omitted)")
    ap.add_argument("--voltages", default="mace_voltage_medium_sp.csv")
    ap.add_argument("--refs", default="M1_magpie_xgb,M3b_siamese_phys")
    ap.add_argument("--mace-models", default="M4d_mace_delta")
    args = ap.parse_args()
    cfg = load_config(args.config)
    df = load_table(cfg)
    rdir, fdir = cfg["paths"]["results_dir"], cfg["paths"]["features_dir"]
    mp_ids = sorted(set(df["id_charge"]) | set(df["id_discharge"]))

    # ---- step 1: membership
    mpath = fdir / "mptrj_membership.csv"
    if args.method == "mptrj":
        print(f"[7b] reading MPtrj ids from {args.parquet}")
        ids, used = mptrj_material_ids(args.parquet, args.column)
        mem = pd.DataFrame({"material_id": mp_ids, "in_mptrj": [m in ids for m in mp_ids]})
        source = f"MPtrj 2022.9 parquet, column '{used}', {len(ids):,} distinct ids"
    else:
        print("[7b] first-calculation dates from the MP API (cutoff 2022-09-30)")
        mem = first_seen_dates(mp_ids)
        source = "MP API first task completion date <= 2022-09-30"
    mem.to_csv(mpath, index=False)
    inm = dict(zip(mem["material_id"], mem["in_mptrj"]))
    print(f"  structures in MPtrj: {sum(inm.values())} / {len(mp_ids)}")

    # ---- step 2: electrode groups
    V = pd.read_csv(fdir / args.voltages)
    V = V.merge(df[["battery_id", "id_charge", "id_discharge"]], on="battery_id")
    seen = V["id_charge"].map(inm).astype(bool) & V["id_discharge"].map(inm).astype(bool)
    unseen = ~V["id_charge"].map(inm).astype(bool) & ~V["id_discharge"].map(inm).astype(bool)
    V["group"] = np.select([seen, unseen], ["seen", "unseen"], "mixed")
    V["m5_abs"] = (V["v_mace"] - V["v_dft"]).abs()
    V["m5_err"] = V["v_mace"] - V["v_dft"]
    counts = V["group"].value_counts().to_dict()

    L = ["# MACE-MP-0 pretraining-leakage audit (Phase 7b)", "",
         f"Membership source: {source}.",
         f"Structures in MPtrj: **{sum(inm.values())} / {len(mp_ids)}**. "
         f"Electrodes: seen (both structures in MPtrj) **{counts.get('seen', 0)}**, "
         f"unseen (neither) **{counts.get('unseen', 0)}**, mixed **{counts.get('mixed', 0)}**.", "",
         f"## M5 zero-shot error by group (all {len(V):,} electrodes)", "",
         "| Group | n | MAE (V) | mean signed error (V) | MAE without Mn/Ni/Co | MAE with Mn/Ni/Co |",
         "|---|---|---|---|---|---|"]
    for g in ("seen", "mixed", "unseen"):
        s = V[V["group"] == g]
        if len(s):
            a, b = s[~s["contains_ood"]], s[s["contains_ood"]]
            L.append(f"| {g} | {len(s)} | {s['m5_abs'].mean():.3f} | {s['m5_err'].mean():+.3f} | "
                     f"{a['m5_abs'].mean():.3f} (n={len(a)}) | {b['m5_abs'].mean():.3f} (n={len(b)}) |")

    # ---- step 3: like-for-like comparison on random-split test electrodes
    models = {"M5_mace_zeroshot": V.set_index("battery_id")["m5_abs"]}
    for m in [x for x in (args.mace_models + "," + args.refs).split(",") if x]:
        e = per_electrode_abs_err(rdir, m)
        if len(e):
            models[m] = e
    common = set.intersection(*[set(s.index) for s in models.values()])
    grp = V.set_index("battery_id")["group"]
    L += ["", f"## Like-for-like: random-split test electrodes covered by every model (n = {len(common)})", "",
          "Per-electrode MAE averaged over the seeds in which it was a test electrode. "
          "Δ = MAE(unseen) − MAE(seen), bootstrap 95% CI.", "",
          "| Model | MAE seen | MAE unseen | Δ unseen − seen (95% CI) |", "|---|---|---|---|"]
    res = {}
    for m, e in models.items():
        e = e[e.index.isin(common)].sort_index()   # identical electrode order for every model
        g = grp.reindex(e.index)
        a, b = e[g == "unseen"].to_numpy(), e[g == "seen"].to_numpy()
        if len(a) >= 5 and len(b) >= 5:
            d, lo, hi = boot_diff(a, b)
            res[m] = (a, b)
            L.append(f"| {m} | {b.mean():.3f} (n={len(b)}) | {a.mean():.3f} (n={len(a)}) | {d:+.3f} [{lo:+.3f}, {hi:+.3f}] |")
        else:
            L.append(f"| {m} | {b.mean() if len(b) else float('nan'):.3f} (n={len(b)}) | "
                     f"{a.mean() if len(a) else float('nan'):.3f} (n={len(a)}) | too few electrodes |")

    # ---- step 4: difference-in-differences and verdict
    L += [""]
    refs = [r for r in args.refs.split(",") if r in res]
    if "M5_mace_zeroshot" in res and refs:
        L += ["## Difference-in-differences: extra degradation of MACE on unseen electrodes", "",
              "DiD = [MAE_M5(unseen) − MAE_M5(seen)] − [MAE_ref(unseen) − MAE_ref(seen)]; "
              "> 0 means MACE loses more on unseen structures than a model without MACE pretraining.", "",
              "| Reference | DiD (V) | 95% CI | relative change M5 | relative change ref |", "|---|---|---|---|---|"]
        a5, b5 = res["M5_mace_zeroshot"]
        rng = np.random.default_rng(1)
        verdicts = []
        for r in refs:
            ar, br = res[r]
            # paired bootstrap over electrodes (same electrodes for both models)
            ia, ib = np.arange(len(a5)), np.arange(len(b5))
            dd = []
            for _ in range(4000):
                sa, sb = rng.choice(ia, len(ia)), rng.choice(ib, len(ib))
                dd.append((a5[sa].mean() - b5[sb].mean()) - (ar[sa].mean() - br[sb].mean()))
            did = (a5.mean() - b5.mean()) - (ar.mean() - br.mean())
            lo, hi = np.percentile(dd, [2.5, 97.5])
            verdicts.append((r, did, lo, hi))
            L.append(f"| {r} | {did:+.3f} | [{lo:+.3f}, {hi:+.3f}] | {100 * (a5.mean() / b5.mean() - 1):+.0f}% | "
                     f"{100 * (ar.mean() / br.mean() - 1):+.0f}% |")
        L += ["", "## Verdict", ""]
        if all(lo > 0 for _, _, lo, _ in verdicts):
            L.append("**MACE degrades significantly more than models without MACE pretraining on structures absent "
                     "from MPtrj.** Its accuracy on seen structures is inflated by pretraining leakage; report the "
                     "unseen-group MAE as its honest error.")
        elif all(hi < 0.05 and lo < 0 for _, _, lo, hi in verdicts):
            L.append("**No evidence of pretraining leakage:** MACE's extra degradation on unseen structures is not "
                     "significant and is bounded below 0.05 V. Its zero-shot accuracy generalises beyond MPtrj.")
        else:
            L.append("**Inconclusive / partial:** the confidence intervals include both no effect and a practically "
                     "relevant effect. Report both group MAEs and state the leakage risk explicitly.")
    else:
        L += ["## Verdict", "",
              f"**Too few unseen electrodes to test** (unseen: {counts.get('unseen', 0)}). Nearly all structures are "
              "in MACE-MP-0's training data: treat M4/M5 results as in-sample with respect to pretraining."]
    L += ["", "_MPtrj = Materials Project 2022.9 GGA/GGA+U relaxation trajectories (CHGNet; used to train MACE-MP-0)._"]
    out = rdir / "mace_leakage_audit.md"
    out.write_text("\n".join(L) + "\n")
    print("\n".join(L))
    print(f"\nSaved -> {out.relative_to(ROOT)}, {mpath.relative_to(ROOT)}")


if __name__ == "__main__":
    main()

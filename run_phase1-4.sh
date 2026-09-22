#!/usr/bin/env bash
# Full real pipeline, Phase 1 -> Phase 4. Run step by step the first time; read each output.
set -euo pipefail
cd "$(dirname "$0")"

echo "=== PHASE 1: data ==="
python src/fetch_data.py          # needs .env with MP_API_KEY; runs once
python src/clean_data.py          # -> results/cleaning_log.csv
python src/eda.py                 # -> results/eda_summary.md   [Checkpoint 1]

echo "=== PHASE 2: splits ==="
python src/make_splits.py         # -> splits/*.json (read-only), results/leakage_report.csv   [Checkpoint 2]

echo "=== PHASE 3: baselines ==="
python src/baseline_mean.py
python src/baseline_composition.py          # ~30-60 min on a laptop CPU
python src/summarize.py                     # [Checkpoint 3]

echo "=== PHASE 4: first GNN ==="
python src/build_graphs.py
python src/train_cgcnn.py --overfit 50      # MUST print PASS
python src/train_cgcnn.py --splits random   # 5 seeds, GPU recommended
python src/summarize.py                     # [Checkpoint 4]

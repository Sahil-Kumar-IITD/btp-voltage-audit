#!/usr/bin/env bash
# Offline end-to-end test on FAKE data (no API key needed). ~5 min on CPU.
# Proves the code runs. The numbers it prints mean nothing.
set -euo pipefail
cd "$(dirname "$0")"
C=configs/smoke.yaml
rm -rf data_smoke
python src/make_mock_data.py --config $C
python src/clean_data.py     --config $C
python src/eda.py            --config $C > /dev/null
python src/make_splits.py    --config $C
python src/baseline_mean.py  --config $C
python src/baseline_composition.py --config $C
python src/build_graphs.py   --config $C
python src/train_cgcnn.py    --config $C --splits all
python src/summarize.py      --config $C
echo; echo "SMOKE TEST PASSED - pipeline runs end to end. Delete data_smoke/ when done."

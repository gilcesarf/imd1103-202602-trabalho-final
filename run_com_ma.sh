#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

python src/train_compare_agents.py \
  --data_csv data/portfolio_dataset_aligned.csv \
  --use_ma_features \
  --total_steps 100000 \
  --seeds 42 43 44 45 46 \
  --output_dir results_com_ma

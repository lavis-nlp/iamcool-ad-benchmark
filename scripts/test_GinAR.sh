#!/bin/bash
# Test GinAR on a CSV dataset (combined evaluation).
# The GinAR architecture is NOT included in this package -- see
# ../models/README.md before running this.
#
# Architecture flags must match train_GinAR.sh exactly, or a saved
# checkpoint won't load.
#
# Usage: test_GinAR.sh <root_path> <dataset> [model_id]
set -e
root_path="${1:?Usage: $0 <root_path> <dataset> [model_id]}"
dataset="${2:?Usage: $0 <root_path> <dataset> [model_id]}"
model_id="${3:-default}"

python run.py \
  --is_training 0 \
  --model GinAR \
  --data "$dataset" \
  --root_path "$root_path" \
  --model_id "$model_id" \
  --seq_len 100 \
  --d_model 64 \
  --e_layers 2 \
  --dropout 0.3 \
  --grap_size 16 \
  --ginar_version 1 \
  --adjacency_matrix \
  --batch_size 64 \
  --anomaly_ratio 1.0 \
  --threshold_mode calibrated

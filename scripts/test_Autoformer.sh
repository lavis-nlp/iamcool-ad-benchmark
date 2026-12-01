#!/bin/bash
# Test Autoformer on a CSV dataset (combined evaluation).
# The Autoformer architecture is NOT included in this package -- see
# ../models/README.md before running this.
#
# Architecture flags must match train_Autoformer.sh exactly, or a saved
# checkpoint won't load.
#
# Usage: test_Autoformer.sh <root_path> <dataset> [model_id]
set -e
root_path="${1:?Usage: $0 <root_path> <dataset> [model_id]}"
dataset="${2:?Usage: $0 <root_path> <dataset> [model_id]}"
model_id="${3:-default}"

python run.py \
  --is_training 0 \
  --model Autoformer \
  --data "$dataset" \
  --root_path "$root_path" \
  --model_id "$model_id" \
  --seq_len 100 \
  --d_model 64 \
  --d_ff 256 \
  --factor 1 \
  --e_layers 4 \
  --dropout 0.5 \
  --batch_size 64 \
  --anomaly_ratio 1.0 \
  --threshold_mode calibrated

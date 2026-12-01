#!/bin/bash
# Test AnomalyTransformer on a CSV dataset (combined evaluation).
# The AnomalyTransformer architecture is NOT included in this package -- see
# ../models/README.md before running this.
#
# Architecture flags must match train_AnomalyTransformer.sh exactly, or a
# saved checkpoint won't load.
#
# Usage: test_AnomalyTransformer.sh <root_path> <dataset> [model_id]
set -e
root_path="${1:?Usage: $0 <root_path> <dataset> [model_id]}"
dataset="${2:?Usage: $0 <root_path> <dataset> [model_id]}"
model_id="${3:-default}"

python run.py \
  --is_training 0 \
  --model AnomalyTransformer \
  --data "$dataset" \
  --root_path "$root_path" \
  --model_id "$model_id" \
  --seq_len 100 \
  --d_model 64 \
  --d_ff 256 \
  --e_layers 5 \
  --dropout 0.6 \
  --batch_size 512 \
  --anomaly_ratio 1.0 \
  --threshold_mode calibrated

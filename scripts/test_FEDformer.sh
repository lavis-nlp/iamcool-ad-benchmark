#!/bin/bash
# Test FEDformer on a CSV dataset (combined evaluation).
# The FEDformer architecture is NOT included in this package -- see
# ../models/README.md before running this.
#
# Architecture flags must match train_FEDformer.sh exactly, or a saved
# checkpoint won't load.
#
# Usage: test_FEDformer.sh <root_path> <dataset> [model_id]
set -e
root_path="${1:?Usage: $0 <root_path> <dataset> [model_id]}"
dataset="${2:?Usage: $0 <root_path> <dataset> [model_id]}"
model_id="${3:-default}"

python run.py \
  --is_training 0 \
  --model FEDformer \
  --data "$dataset" \
  --root_path "$root_path" \
  --model_id "$model_id" \
  --seq_len 100 \
  --d_model 512 \
  --d_ff 512 \
  --e_layers 6 \
  --dropout 0.1 \
  --batch_size 512 \
  --anomaly_ratio 1.0 \
  --threshold_mode calibrated

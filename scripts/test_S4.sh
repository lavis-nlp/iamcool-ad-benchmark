#!/bin/bash
# Test S4 on a CSV dataset (combined evaluation).
# The S4 architecture is NOT included in this package -- see
# ../models/README.md before running this.
#
# Architecture flags must match train_S4.sh exactly, or a saved checkpoint
# won't load.
#
# Usage: test_S4.sh <root_path> <dataset> [model_id]
set -e
root_path="${1:?Usage: $0 <root_path> <dataset> [model_id]}"
dataset="${2:?Usage: $0 <root_path> <dataset> [model_id]}"
model_id="${3:-default}"

python run.py \
  --is_training 0 \
  --model S4 \
  --data "$dataset" \
  --root_path "$root_path" \
  --model_id "$model_id" \
  --seq_len 100 \
  --d_model 512 \
  --d_ff 32 \
  --e_layers 6 \
  --dropout 0.6 \
  --expand 2 \
  --d_conv 4 \
  --label_len 48 \
  --batch_size 128 \
  --anomaly_ratio 1.0 \
  --threshold_mode calibrated

#!/bin/bash
# Train ExampleAutoencoder on a CSV dataset (combined test evaluation runs
# automatically at the end). The ExampleAutoencoder architecture is NOT included in
# this package -- see ../models/README.md before running this.
#
# Usage: train_ExampleAutoencoder.sh <root_path> <dataset> [model_id]
set -e
root_path="${1:?Usage: $0 <root_path> <dataset> [model_id]}"
dataset="${2:?Usage: $0 <root_path> <dataset> [model_id]}"
model_id="${3:-default}"

python run.py \
  --is_training 1 \
  --model ExampleAutoencoder \
  --data "$dataset" \
  --root_path "$root_path" \
  --model_id "$model_id" \
  --seq_len 100 \
  --d_model 64 \
  --e_layers 2 \
  --batch_size 64 \
  --train_epochs 20 \
  --anomaly_ratio 1.0 \
  --threshold_mode calibrated

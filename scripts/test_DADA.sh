#!/bin/bash
# Test DADA on a CSV dataset (combined evaluation). Zero-shot/frozen model -- no training step, no train_DADA.sh.
# The DADA architecture is NOT included in this package -- see
# ../models/README.md before running this.
#
# --seq_len must stay 100: DADA's checkpoint bakes in that window length.
#
# Usage: test_DADA.sh <root_path> <dataset> [model_id]
set -e
root_path="${1:?Usage: $0 <root_path> <dataset> [model_id]}"
dataset="${2:?Usage: $0 <root_path> <dataset> [model_id]}"
model_id="${3:-default}"

python run.py \
  --is_training 0 \
  --model DADA \
  --data "$dataset" \
  --root_path "$root_path" \
  --model_id "$model_id" \
  --seq_len 100 \
  --d_model 64 \
  --e_layers 2 \
  --batch_size 64 \
  --anomaly_ratio 1.0 \
  --threshold_mode calibrated

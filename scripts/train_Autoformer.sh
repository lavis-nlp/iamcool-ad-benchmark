#!/bin/bash
# Train Autoformer on a CSV dataset (combined test evaluation runs
# automatically at the end). The Autoformer architecture is NOT included in
# this package -- see ../models/README.md before running this.
#
# d_model/d_ff/factor/e_layers/dropout: best config from the original
# pipeline's baseline sweep (F1=0.4278, fluent-sweep-6/thw1pqu0).
#
# Usage: train_Autoformer.sh <root_path> <dataset> [model_id]
set -e
root_path="${1:?Usage: $0 <root_path> <dataset> [model_id]}"
dataset="${2:?Usage: $0 <root_path> <dataset> [model_id]}"
model_id="${3:-default}"

python run.py \
  --is_training 1 \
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
  --train_epochs 20 \
  --anomaly_ratio 1.0 \
  --threshold_mode calibrated

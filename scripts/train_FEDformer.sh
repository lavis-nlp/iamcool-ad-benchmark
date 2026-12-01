#!/bin/bash
# Train FEDformer on a CSV dataset (combined test evaluation runs
# automatically at the end). The FEDformer architecture is NOT included in
# this package -- see ../models/README.md before running this.
#
# d_model/d_ff/e_layers/dropout/batch_size: best config from the original
# pipeline's baseline sweep (F1=0.5807, rose-sweep-7/f3k3x7mg).
#
# Usage: train_FEDformer.sh <root_path> <dataset> [model_id]
set -e
root_path="${1:?Usage: $0 <root_path> <dataset> [model_id]}"
dataset="${2:?Usage: $0 <root_path> <dataset> [model_id]}"
model_id="${3:-default}"

python run.py \
  --is_training 1 \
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
  --train_epochs 20 \
  --anomaly_ratio 1.0 \
  --threshold_mode calibrated

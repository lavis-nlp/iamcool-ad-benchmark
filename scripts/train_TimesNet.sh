#!/bin/bash
# Train TimesNet on a CSV dataset (combined test evaluation runs
# automatically at the end). The TimesNet architecture is NOT included in
# this package -- see ../models/README.md before running this.
#
# d_model/d_ff/e_layers/top_k/dropout: best config from the original
# pipeline's baseline sweep (F1=0.4757, scarlet-sweep-10/fsnkza4x).
#
# Usage: train_TimesNet.sh <root_path> <dataset> [model_id]
set -e
root_path="${1:?Usage: $0 <root_path> <dataset> [model_id]}"
dataset="${2:?Usage: $0 <root_path> <dataset> [model_id]}"
model_id="${3:-default}"

python run.py \
  --is_training 1 \
  --model TimesNet \
  --data "$dataset" \
  --root_path "$root_path" \
  --model_id "$model_id" \
  --seq_len 100 \
  --d_model 256 \
  --d_ff 128 \
  --e_layers 1 \
  --top_k 2 \
  --dropout 0.6 \
  --batch_size 512 \
  --train_epochs 20 \
  --anomaly_ratio 1.0 \
  --threshold_mode calibrated

#!/bin/bash
# Train GinAR on a CSV dataset (combined test evaluation runs
# automatically at the end). The GinAR architecture is NOT included in
# this package -- see ../models/README.md before running this.
#
# d_model/e_layers/dropout/grap_size/lr: best config from the original
# pipeline's baseline sweep (F1=0.6192, ethereal-sweep-5/mnyiinpr).
# adjacency_matrix/ginar_version are GinAR's own structural requirement.
#
# Usage: train_GinAR.sh <root_path> <dataset> [model_id]
set -e
root_path="${1:?Usage: $0 <root_path> <dataset> [model_id]}"
dataset="${2:?Usage: $0 <root_path> <dataset> [model_id]}"
model_id="${3:-default}"

python run.py \
  --is_training 1 \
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
  --learning_rate 0.002972067219951138 \
  --train_epochs 20 \
  --anomaly_ratio 1.0 \
  --threshold_mode calibrated

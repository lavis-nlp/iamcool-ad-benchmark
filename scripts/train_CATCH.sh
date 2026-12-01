#!/bin/bash
# Train CATCH on a CSV dataset (combined test evaluation runs
# automatically at the end). The CATCH architecture is NOT included in
# this package -- see ../models/README.md before running this.
#
# d_model/d_ff/e_layers/dropout/cf_dim/score_lambda: best config from the
# original pipeline's baseline sweep (F1=0.4178, fallen-sweep-1/dfs20clk).
# n_heads/patch_size/patch_stride/head_dim/dc_lambda/auxi_lambda/
# catch_mask_lr are CATCH's own fixed (non-swept) values.
#
# Usage: train_CATCH.sh <root_path> <dataset> [model_id]
set -e
root_path="${1:?Usage: $0 <root_path> <dataset> [model_id]}"
dataset="${2:?Usage: $0 <root_path> <dataset> [model_id]}"
model_id="${3:-default}"

python run.py \
  --is_training 1 \
  --model CATCH \
  --data "$dataset" \
  --root_path "$root_path" \
  --model_id "$model_id" \
  --seq_len 100 \
  --d_model 16 \
  --d_ff 512 \
  --e_layers 2 \
  --dropout 0.6 \
  --n_heads 2 \
  --catch_patch_size 16 \
  --catch_patch_stride 8 \
  --cf_dim 128 \
  --head_dim 64 \
  --dc_lambda 0.005 \
  --auxi_lambda 0.005 \
  --score_lambda 0.009656492286780003 \
  --catch_mask_lr 0.00001 \
  --batch_size 64 \
  --train_epochs 20 \
  --anomaly_ratio 1.0 \
  --threshold_mode calibrated

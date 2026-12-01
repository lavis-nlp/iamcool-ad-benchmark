"""Entry point: train and/or test one model on one CSV dataset.

    python run.py --is_training 1 --model ExampleAutoencoder --data <name> --root_path data ...
    python run.py --is_training 0 --model ExampleAutoencoder --data <name> --root_path data ...

See README.md for the full option list and scripts/ for ready-made examples.
"""

import argparse
import json
import logging
import os

import numpy as np
import torch
from torch.optim import Adam
from torch.utils.data import DataLoader

from iamcool_ad_benchmark.data_loader import (
    ALARM_COLUMNS, build_feature_plan, build_split, fit_split_scaler, load_split_dfs,
    resolve_calibration_split,
)
from iamcool_ad_benchmark.evaluation import evaluate_scores, select_threshold
from iamcool_ad_benchmark.losses import mse_loss
from iamcool_ad_benchmark.models import build_model, is_zero_shot
from iamcool_ad_benchmark.utils import EarlyStopping, get_device, set_seed

# Columns present in the raw export that are neither the ground-truth label
# (`Alarm`) nor a real sensor reading -- excluded from the feature set
# entirely so they are never fed into a model as if they were a sensor.
DROP_COLUMNS = ["Alarm (Temp. zu hoch)", "Alarm (Temp. zu tief)", "Alarm Gesamt"]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)

    p.add_argument("--model", required=True,
                    help="Registered model name, see src/iamcool_ad_benchmark/models/__init__.py")
    p.add_argument("--data", required=True, help="Dataset name (subfolder of --root_path)")
    p.add_argument("--root_path", default="data",
                    help="Folder containing <data>/<split>/*.csv, or <data>/<split>/data|label/... "
                         "(IAMCOOL-AD's own nested layout, see examples/download_dataset.py -- "
                         "data_loader.py loads and prepares it directly, no conversion step)")
    p.add_argument("--sampling_minutes", type=float, default=5.0,
                    help="Sampling interval, for timestamp reconstruction when --root_path points at the "
                         "nested layout (IAMCOOL-AD); unused for the flat layout (e.g. the toy dataset)")
    p.add_argument("--eval_label", default="Alarm Temp", choices=["Alarm Temp", "Alarm Operation Off + Temp"],
                    help="Which IAMCOOL-AD label column becomes the ground truth `Alarm`; only affects the "
                         "nested layout (unused for the flat layout, e.g. the toy dataset)")
    p.add_argument("--calibration_split", default="calibration",
                    help="Directory name read for threshold calibration/scaler fitting. Falls back to "
                         "'train' automatically if this directory doesn't exist (see "
                         "data_loader.resolve_calibration_split) -- IAMCOOL-AD has no dedicated "
                         "calibration split on disk, only train/val/test")
    p.add_argument("--is_training", type=int, default=1, choices=[0, 1])

    p.add_argument("--seq_len", type=int, default=100)
    p.add_argument("--step", type=int, default=None, help="Window stride; defaults to --seq_len (tumbling windows)")

    # Model-specific hyperparameters (--d_model..--adjacency_matrix); real
    # per-model values come from a sweep, see scripts/train_<Model>.sh.
    p.add_argument("--d_model", type=int, default=64)
    p.add_argument("--e_layers", type=int, default=2, help="Passed through to the model; unused by ExampleAutoencoder")
    p.add_argument("--dropout", type=float, default=0.1,
                    help="Passed through to the model; unused by ExampleAutoencoder")
    p.add_argument("--d_ff", type=int, default=None,
                    help="Feed-forward dim; used by AnomalyTransformer/FEDformer/S4/CATCH/TimesNet/Autoformer. "
                         "Defaults to --d_model if not set")
    p.add_argument("--top_k", type=int, default=2, help="TimesNet-specific period count; unused otherwise")
    p.add_argument("--factor", type=int, default=1, help="Autoformer-specific auto-correlation factor; unused otherwise")
    p.add_argument("--expand", type=int, default=2, help="S4-specific SSM expansion factor; unused otherwise")
    p.add_argument("--d_conv", type=int, default=4, help="S4-specific conv kernel size; unused otherwise")
    p.add_argument("--label_len", type=int, default=48, help="S4-specific decoder context length; unused otherwise")
    p.add_argument("--n_heads", type=int, default=2, help="CATCH-specific attention head count; unused otherwise")
    p.add_argument("--catch_patch_size", type=int, default=16, help="CATCH-specific; unused otherwise")
    p.add_argument("--catch_patch_stride", type=int, default=8, help="CATCH-specific; unused otherwise")
    p.add_argument("--cf_dim", type=int, default=128, help="CATCH-specific channel-frequency dim; unused otherwise")
    p.add_argument("--head_dim", type=int, default=64, help="CATCH-specific; unused otherwise")
    p.add_argument("--dc_lambda", type=float, default=0.005, help="CATCH-specific loss term weight; unused otherwise")
    p.add_argument("--auxi_lambda", type=float, default=0.005, help="CATCH-specific loss term weight; unused otherwise")
    p.add_argument("--score_lambda", type=float, default=0.2, help="CATCH-specific loss term weight; unused otherwise")
    p.add_argument("--catch_mask_lr", type=float, default=1e-5,
                    help="CATCH-specific learning rate for its mask parameters; unused otherwise")
    p.add_argument("--grap_size", type=int, default=16, help="GinAR-specific sensor-graph size; unused otherwise")
    p.add_argument("--ginar_version", type=int, default=1, help="GinAR-specific; unused otherwise")
    p.add_argument("--adjacency_matrix", action="store_true",
                    help="GinAR-specific: build/pass a sensor adjacency matrix; unused otherwise")

    p.add_argument("--variable_context", action="store_true")
    p.add_argument("--vc_fill_strategy", default="zero", choices=["zero", "mean", "median", "context_regression"],
                    help="Mirrors the original pipeline's FeatureSchema fill strategies exactly -- see "
                         "data_loader.py's module docstring for the precise two-step fill semantics")
    p.add_argument("--reg_ctx_strategy", default="global", choices=["global", "per_ctx"],
                    help="Only used by --vc_fill_strategy context_regression -- the original's "
                         "'global_regression' ('global') vs. 'local_regression' ('per_ctx') sweep names")
    p.add_argument("--add_missing_mask_features", action="store_true",
                    help="Appends one <col>_missing column per schema column (every --vc_fill_strategy); "
                         "see data_loader.py's module docstring for the exact (original-matching) value "
                         "convention")

    p.add_argument("--no_scaling", action="store_true",
                    help="Disable scaling entirely (default: a StandardScaler fit on the calibration "
                         "split's numeric columns only, mirroring the original pipeline's ScalerManager; "
                         "boolean 0/1 columns are never scaled)")

    p.add_argument("--drop_anomalies", action="store_true",
                    help="train/val: drop windows containing an active Alarm or Alarm Operation Off point "
                         "(mirrors the original pipeline's Alarm-Anlage filter); no-op if those columns "
                         "are absent (e.g. the toy dataset)")
    p.add_argument("--drop_test_off_windows", action="store_true",
                    help="calibration/test: drop windows containing an active Alarm Operation Off point "
                         "(mirrors the original pipeline's Alarm-Betrieb-Aus filter); no-op if that "
                         "column is absent")

    p.add_argument("--anomaly_ratio", type=float, default=1.0, help="Expected %% anomalous points, for --threshold_mode ratio")
    p.add_argument("--threshold_mode", default="calibrated", choices=["ratio", "calibrated", "pointwise"])

    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--train_epochs", type=int, default=20)
    p.add_argument("--patience", type=int, default=5)
    p.add_argument("--learning_rate", type=float, default=1e-3)

    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--use_gpu", action="store_true", default=True)
    p.add_argument("--seed", type=int, default=2021)
    p.add_argument("--checkpoints", default="checkpoints")
    p.add_argument("--results_dir", default="results")
    p.add_argument("--model_id", default="run")
    return p.parse_args()


def build_loader(dataset, batch_size, shuffle):
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)


def batch_to_device(batch, device):
    return {"x": batch["x"].float().to(device)}


def train_model(model, train_set, val_set, args, device, ckpt_dir):
    train_loader = build_loader(train_set, args.batch_size, shuffle=True)
    val_loader = build_loader(val_set, args.batch_size, shuffle=False)
    optimizer = Adam(model.parameters(), lr=args.learning_rate)
    early_stopping = EarlyStopping(patience=args.patience)

    for epoch in range(args.train_epochs):
        model.train()
        train_losses = []
        for batch in train_loader:
            inputs = batch_to_device(batch, device)
            optimizer.zero_grad()
            pred = model(inputs["x"])
            loss = mse_loss(pred, inputs["x"])
            loss.backward()
            optimizer.step()
            train_losses.append(loss.item())

        model.eval()
        val_losses = []
        with torch.no_grad():
            for batch in val_loader:
                inputs = batch_to_device(batch, device)
                pred = model(inputs["x"])
                val_losses.append(mse_loss(pred, inputs["x"]).item())

        train_loss, val_loss = float(np.mean(train_losses)), float(np.mean(val_losses))
        logging.info(f"epoch {epoch + 1}/{args.train_epochs} - train_loss {train_loss:.6f} - val_loss {val_loss:.6f}")
        early_stopping(val_loss, model, ckpt_dir)
        if early_stopping.early_stop:
            logging.info("Early stopping.")
            break

    model.load_state_dict(torch.load(os.path.join(ckpt_dir, "checkpoint.pth")))
    return model


def score_dataset(model, dataset, args, device):
    """Runs the model over every window, reassembles each unit's per-timestep
    score/label timeline (tumbling windows => a plain concatenation in order
    reconstructs the unit's timeline, modulo any remainder tail shorter than
    --seq_len). Returns per-unit lists, aligned with dataset.unit_ids."""
    zero_shot = is_zero_shot(args.model)
    loader = build_loader(dataset, args.batch_size, shuffle=False)
    if not zero_shot:
        model.eval()

    scores_by_unit = {i: [] for i in range(len(dataset.unit_ids))}
    labels_by_unit = {i: [] for i in range(len(dataset.unit_ids))}
    windows_by_unit = {i: [] for i in range(len(dataset.unit_ids))}  # (start, score, label) for ordering

    with torch.no_grad():
        for batch in loader:
            inputs = batch_to_device(batch, device)
            if zero_shot:
                score = model.score_batch(inputs["x"])
                score = score.detach().cpu().numpy() if torch.is_tensor(score) else np.asarray(score)
            else:
                pred = model(inputs["x"])
                score = torch.mean((pred - inputs["x"]) ** 2, dim=-1).detach().cpu().numpy()
            label = batch["y"].numpy()
            unit_idx = batch["unit_idx"].numpy()
            for b in range(len(unit_idx)):
                windows_by_unit[int(unit_idx[b])].append((score[b], label[b]))

    per_unit_scores, per_unit_labels = [], []
    for i in range(len(dataset.unit_ids)):
        windows = windows_by_unit[i]
        per_unit_scores.append(np.concatenate([w[0] for w in windows], axis=0))
        per_unit_labels.append(np.concatenate([w[1] for w in windows], axis=0))
    return per_unit_scores, per_unit_labels, dataset.unit_ids


def gt_alarm(labels):
    return labels[:, ALARM_COLUMNS.index("Alarm")].astype(bool)


def repeat_unit_ids(per_unit_arrays):
    """One segment id per point, for `affiliation_seg` and segment-boundary-
    aware point-adjustment -- lets a pooled (combined) array still treat
    each unit as its own real segment."""
    return np.concatenate([np.full(len(a), i) for i, a in enumerate(per_unit_arrays)])


def run_eval(args, cal_scores, cal_labels, test_scores, test_labels):
    cal_energy = np.concatenate(cal_scores)
    cal_gt = gt_alarm(np.concatenate(cal_labels))
    cal_segment_ids = repeat_unit_ids(cal_scores)
    threshold = select_threshold(
        args.threshold_mode, cal_energy, cal_gt, args.anomaly_ratio, segment_ids=cal_segment_ids
    )

    test_energy = np.concatenate(test_scores)
    test_gt = gt_alarm(np.concatenate(test_labels))
    segment_ids = repeat_unit_ids(test_scores)
    return {"combined": evaluate_scores(test_energy, test_gt, threshold, segment_ids=segment_ids)}


def main():
    args = parse_args()
    if args.step is None:
        args.step = args.seq_len
    if args.d_ff is None:
        args.d_ff = args.d_model
    set_seed(args.seed)
    device = get_device(args.gpu, args.use_gpu)

    setting = f"{args.model}_{args.data}_sl{args.seq_len}_dm{args.d_model}_{args.model_id}"
    result_dir = os.path.join(args.results_dir, args.model, setting)
    ckpt_dir = os.path.join(args.checkpoints, args.model, setting)
    os.makedirs(result_dir, exist_ok=True)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(message)s",
        handlers=[logging.FileHandler(os.path.join(result_dir, "train.log")), logging.StreamHandler()],
    )
    with open(os.path.join(result_dir, "config.json"), "w") as f:
        json.dump(vars(args), f, indent=2)

    train_dfs = load_split_dfs(args.root_path, args.data, "train", args.sampling_minutes, args.eval_label)
    plan = build_feature_plan(
        train_dfs, args.variable_context, args.vc_fill_strategy, DROP_COLUMNS, args.reg_ctx_strategy
    )

    calibration_split = resolve_calibration_split(args.root_path, args.data, args.calibration_split)
    if calibration_split != args.calibration_split:
        logging.info(f"No '{args.calibration_split}' split found; using '{calibration_split}' for calibration.")

    # Fit on calibration, not train (see data_loader.fit_split_scaler's docstring).
    scaler_state = None if args.no_scaling else fit_split_scaler(
        args.root_path, args.data, calibration_split, plan, args
    )

    train_set, feature_names = build_split(args.root_path, args.data, "train", plan, args, scaler_state)
    val_set, _ = build_split(args.root_path, args.data, "val", plan, args, scaler_state)
    calibration_set, _ = build_split(
        args.root_path, args.data, calibration_split, plan, args, scaler_state, filter_role="calibration"
    )
    test_set, _ = build_split(args.root_path, args.data, "test", plan, args, scaler_state)

    args.enc_in = len(feature_names)
    args.c_out = args.enc_in

    model = build_model(args.model, args)
    zero_shot = is_zero_shot(args.model)
    if not zero_shot:
        model = model.to(device)

    if zero_shot:
        if args.is_training:
            logging.info(f"{args.model} is a zero-shot model; skipping training.")
    elif args.is_training:
        model = train_model(model, train_set, val_set, args, device, ckpt_dir)
    else:
        ckpt_path = os.path.join(ckpt_dir, "checkpoint.pth")
        if not os.path.exists(ckpt_path):
            raise FileNotFoundError(
                f"--is_training 0 requires an existing checkpoint at {ckpt_path} "
                f"(train with --is_training 1 and the same --model/--data/--seq_len/--d_model/--model_id first)."
            )
        model.load_state_dict(torch.load(ckpt_path, map_location=device))
        logging.info(f"Loaded checkpoint from {ckpt_path}")

    cal_scores, cal_labels, _ = score_dataset(model, calibration_set, args, device)
    test_scores, test_labels, _ = score_dataset(model, test_set, args, device)

    results = run_eval(args, cal_scores, cal_labels, test_scores, test_labels)
    with open(os.path.join(result_dir, "metrics.json"), "w") as f:
        json.dump(results, f, indent=2)
    np.save(os.path.join(result_dir, "scores_test.npy"), np.array(test_scores, dtype=object), allow_pickle=True)
    np.save(os.path.join(result_dir, "labels_test.npy"), np.array(test_labels, dtype=object), allow_pickle=True)
    logging.info(f"Done. Results written to {result_dir}")


if __name__ == "__main__":
    main()

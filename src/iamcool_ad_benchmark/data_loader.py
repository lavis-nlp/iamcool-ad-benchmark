"""CSV data loading: one unit per (split, store_id, unit_id), windowed into a
torch Dataset. Two layouts, auto-detected per split (see `discover_units`):

  - flat (e.g. the toy dataset): <data_root>/<dataset>/<split>/<store_id>_<unit_id>.csv
    -- columns: timestamp, <sensors>, Alarm, plus other Alarm-* columns
    excluded via `drop_columns` (see run.py's DROP_COLUMNS).
  - nested (IAMCOOL-AD's real layout, as downloaded by
    examples/download_dataset.py): <data_root>/<dataset>/<split>/data|label/
    <store_id>/<unit_id>/<start>_<end>_{x,y}.csv -- segments per unit are
    concatenated chronologically and tagged with a `segment_id` so windows
    never cross a segment gap; `--eval_label` (`Alarm Temp` default, or
    `Alarm Operation Off + Temp`) picks which y column becomes `Alarm`.

Ground truth: the single `Alarm` column (see ALARM_COLUMNS). `segment_id`
and `Alarm Operation Off` default to "one segment, nothing filtered" on the
flat layout (e.g. the toy dataset).

Variable sensor sets across units: default intersects columns (common
sensors only); `--variable_context` aligns every unit to the union seen in
`train`, filling new columns per `--vc_fill_strategy`.

Scaling (`fit_split_scaler`/`apply_scaler`, default on, `--no_scaling` to
disable): a `StandardScaler` fit on the **calibration** split's numeric
columns only (not train -- the clean, held-out slice meant to represent
deployment-time input), bool columns passed through unscaled.
`resolve_calibration_split` falls back to `train` when no calibration split
exists on disk (e.g. the nested layout). Only the `global` scaler strategy
is implemented (one scaler on the pooled calibration split).

`--vc_fill_strategy`: `zero` (default, fills with 0.0), `mean`/`median`
(TRAIN column stat; bool columns always 0.0), `context_regression`
(`--reg_ctx_strategy {global, per_ctx}`): predicts a missing column from a
unit's other numeric columns via a TRAIN-fit `LinearRegression`/
`LogisticRegression` -- `global` uses one model per feature trained on
whatever numeric columns are always present in TRAIN; `per_ctx` picks, per
unit, the fitted model whose context is the largest available subset (see
`_find_best_ctx_model`). Falls back to 0.0 if no model applies. A column
present for a unit but with sporadic internal gaps is always filled with
plain 0.0, regardless of strategy (see `align_unit`).

`--add_missing_mask_features` appends one `<col>_missing` flag per schema
column for every unit (1.0 = present, 0.0 = filled in).
"""

import os
import re
from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.preprocessing import StandardScaler
from torch.utils.data import Dataset

ALARM_COLUMNS = ["Alarm"]  # single ground-truth label, see module docstring
SEGMENT_ID_COLUMN = "segment_id"
OPERATION_OFF_COLUMN = "Alarm Operation Off"
UNIT_FILENAME_RE = re.compile(r"^(?P<store_id>.+)_(?P<unit_id>[^_]+)\.csv$")

SEGMENT_FILENAME_RE = re.compile(r"^(?P<start>\d{8}_\d{4})_(?P<end>\d{8}_\d{4})_x\.csv$")
EVAL_LABEL_CHOICES = ("Alarm Temp", "Alarm Operation Off + Temp")  # which y column --eval_label selects
DEFAULT_EVAL_LABEL = "Alarm Temp"
DEFAULT_SAMPLING_MINUTES = 5.0
VC_FILL_STRATEGIES = ("zero", "mean", "median", "context_regression")
REG_CTX_STRATEGIES = ("global", "per_ctx")  # original's "global_regression" / "local_regression" sweep names


def _finalize_unit_df(df):
    if "timestamp" in df.columns:
        df["timestamp"] = pd.to_datetime(df["timestamp"])
        df = df.sort_values("timestamp").reset_index(drop=True)
    return df


def load_unit_csv(path):
    return _finalize_unit_df(pd.read_csv(path))


def _load_segment(data_file, label_file, sampling_minutes, eval_label):
    """One <start>_<end>_{x,y}.csv segment pair -> a dataframe with a
    reconstructed `timestamp` column and `eval_label` renamed to `Alarm`
    (see module docstring)."""
    m = SEGMENT_FILENAME_RE.match(os.path.basename(data_file))
    if not m:
        raise ValueError(f"Segment filename must be '<start>_<end>_x.csv', got: {data_file}")
    start = pd.to_datetime(m["start"], format="%Y%m%d_%H%M")

    x = pd.read_csv(data_file, index_col="index")
    y = pd.read_csv(label_file, index_col="index", true_values=["True"], false_values=["False"])
    if len(x) != len(y):
        raise ValueError(f"Row count mismatch between {data_file} and {label_file}")

    gt_candidates = [eval_label] if eval_label == "Alarm" else [eval_label, "Alarm"]
    gt_col = next((c for c in gt_candidates if c in y.columns), None)
    if gt_col is None:
        raise ValueError(f"None of {gt_candidates} found in {label_file}'s columns: {list(y.columns)}")

    df = x.reset_index(drop=True)
    df.insert(0, "timestamp", start + pd.to_timedelta(x.index.to_numpy() * sampling_minutes, unit="min"))
    df[ALARM_COLUMNS[0]] = y[gt_col].to_numpy()
    if OPERATION_OFF_COLUMN in y.columns:
        df[OPERATION_OFF_COLUMN] = y[OPERATION_OFF_COLUMN].to_numpy()
    return df


def _load_nested_unit(data_dir, label_dir, sampling_minutes, eval_label):
    """Concatenates every segment of one (store_id, unit_id) in chronological
    order, tagging each with its own `segment_id` so a window is never built
    across the gap between two segments."""
    segment_files = sorted(f for f in os.listdir(data_dir) if f.endswith("_x.csv"))
    frames = []
    for segment_id, fname in enumerate(segment_files):
        data_file = os.path.join(data_dir, fname)
        label_file = os.path.join(label_dir, fname.replace("_x.csv", "_y.csv"))
        df = _load_segment(data_file, label_file, sampling_minutes, eval_label)
        df[SEGMENT_ID_COLUMN] = segment_id
        frames.append(df)
    return _finalize_unit_df(pd.concat(frames, ignore_index=True))


def discover_units(data_root, dataset, split, sampling_minutes=DEFAULT_SAMPLING_MINUTES, eval_label=DEFAULT_EVAL_LABEL):
    """Sorted list of (store_id, unit_id, loader) for every unit in
    <data_root>/<dataset>/<split>/; auto-detects the layout (see module
    docstring). `eval_label` only affects the nested layout."""
    split_dir = os.path.join(data_root, dataset, split)
    if not os.path.isdir(split_dir):
        raise FileNotFoundError(f"No such split directory: {split_dir}")

    nested_data_dir, nested_label_dir = os.path.join(split_dir, "data"), os.path.join(split_dir, "label")
    if os.path.isdir(nested_data_dir) and os.path.isdir(nested_label_dir):
        units = []
        for store_id in sorted(os.listdir(nested_data_dir)):
            store_dir = os.path.join(nested_data_dir, store_id)
            if not os.path.isdir(store_dir):
                continue
            for unit_id in sorted(os.listdir(store_dir)):
                data_dir = os.path.join(store_dir, unit_id)
                if not os.path.isdir(data_dir):
                    continue
                label_dir = os.path.join(nested_label_dir, store_id, unit_id)
                loader = lambda d=data_dir, l=label_dir: _load_nested_unit(d, l, sampling_minutes, eval_label)
                units.append((store_id, unit_id, loader))
        if not units:
            raise FileNotFoundError(f"No units found in {nested_data_dir}")
        return units

    units = []
    for fname in sorted(os.listdir(split_dir)):
        if not fname.endswith(".csv"):
            continue
        m = UNIT_FILENAME_RE.match(fname)
        if not m:
            raise ValueError(f"Unit CSV filename must be '<store_id>_<unit_id>.csv', got: {fname}")
        path = os.path.join(split_dir, fname)
        units.append((m["store_id"], m["unit_id"], lambda p=path: load_unit_csv(p)))
    if not units:
        raise FileNotFoundError(f"No unit CSVs found in {split_dir}")
    return units


def load_split_dfs(data_root, dataset, split, sampling_minutes=DEFAULT_SAMPLING_MINUTES, eval_label=DEFAULT_EVAL_LABEL):
    return [loader() for _, _, loader in discover_units(data_root, dataset, split, sampling_minutes, eval_label)]


def resolve_calibration_split(data_root, dataset, calibration_split):
    """IAMCOOL-AD has no dedicated calibration split on disk, only
    train/val/test, so this falls back to `train` automatically when the
    requested calibration directory doesn't exist."""
    if os.path.isdir(os.path.join(data_root, dataset, calibration_split)):
        return calibration_split
    return "train"


def sensor_columns(df, drop_columns=()):
    excluded = set(ALARM_COLUMNS) | set(drop_columns) | {SEGMENT_ID_COLUMN, OPERATION_OFF_COLUMN}
    return [c for c in df.columns if c != "timestamp" and c not in excluded]


def _bool_columns(train_dfs, columns):
    """A column is boolean iff every value seen for it across TRAIN
    (ignoring NaN) is 0 or 1 -- mirrors ScalerManager.detect_feature_types."""
    bool_cols = set()
    for col in columns:
        values = pd.concat([df[col] for df in train_dfs if col in df.columns], ignore_index=True).dropna()
        if values.empty or values.isin([0.0, 1.0]).all():
            bool_cols.add(col)
    return bool_cols


def _get_context(df, target, numeric_cols):
    """Sorted tuple of numeric columns present (and not entirely NaN) in
    `df`, excluding `target` -- mirrors FeatureSchema.get_context."""
    return tuple(sorted(c for c in numeric_cols if c != target and c in df.columns and not df[c].isna().all()))


def _fit_regression_model(X, y, is_bool):
    """LinearRegression for a numeric target, LogisticRegression for a
    boolean one; None if there's fewer than 2 classes to classify (mirrors
    the original's own silent skip in that case)."""
    if is_bool:
        y = y.astype(int)
        if len(np.unique(y)) < 2:
            return None
        model = LogisticRegression(max_iter=1000)
    else:
        model = LinearRegression()
    model.fit(X, y)
    return model


def _fit_global_regression_models(train_dfs, variable_cols, global_context, bool_cols):
    """One model per variable feature, predicted from `global_context`
    (every numeric column present in every TRAIN unit)."""
    models = {}
    if not global_context:
        return models
    for target in variable_cols:
        X_parts, y_parts = [], []
        for df in train_dfs:
            if target not in df.columns:
                continue
            subset = df[list(global_context) + [target]].dropna()
            if subset.empty:
                continue
            X_parts.append(subset[list(global_context)].values)
            y_parts.append(subset[target].values)
        if not X_parts:
            continue
        model = _fit_regression_model(np.concatenate(X_parts), np.concatenate(y_parts), target in bool_cols)
        if model is not None:
            models[target] = {"model": model, "is_classification": target in bool_cols}
    return models


def _fit_per_ctx_regression_models(train_dfs, variable_cols, numeric_cols, bool_cols):
    """One model per (target, context signature) pair, pooled from every
    TRAIN unit whose own columns are a superset of that context."""
    needed = defaultdict(set)
    for df in train_dfs:
        for target in variable_cols:
            if target not in df.columns:
                ctx = _get_context(df, target, numeric_cols)
                if ctx:
                    needed[target].add(ctx)

    models = defaultdict(dict)
    for target, contexts in needed.items():
        for ctx in contexts:
            X_parts, y_parts = [], []
            for df in train_dfs:
                if target not in df.columns or df[target].isna().all() or not set(ctx).issubset(df.columns):
                    continue
                subset = df[list(ctx) + [target]].dropna()
                if subset.empty:
                    continue
                X_parts.append(subset[list(ctx)].values)
                y_parts.append(subset[target].values)
            if not X_parts:
                continue
            model = _fit_regression_model(np.concatenate(X_parts), np.concatenate(y_parts), target in bool_cols)
            if model is not None:
                models[target][ctx] = {"model": model, "ctx": ctx, "is_classification": target in bool_cols}
    return models


def _find_best_ctx_model(target, available_ctx, models_by_target):
    """Among the fitted (target, ctx) models, the one whose ctx is a subset
    of `available_ctx` with the largest overlap."""
    candidates = [
        (len(ctx), entry) for ctx, entry in models_by_target.get(target, {}).items() if set(ctx).issubset(available_ctx)
    ]
    if not candidates:
        return None
    return max(candidates, key=lambda c: c[0])[1]


def _predict_missing(df, target, plan):
    """Predicts one entirely-missing column for `context_regression`, or
    None if no suitable model is available (caller falls back to 0.0)."""
    if plan.reg_ctx_strategy == "global":
        entry = plan.global_reg_models.get(target)
        ctx = plan.global_reg_context
    else:
        ctx = _get_context(df, target, plan.numeric_cols)
        entry = _find_best_ctx_model(target, set(ctx), plan.per_ctx_reg_models) if ctx else None
        ctx = entry["ctx"] if entry else ()
    if entry is None or not ctx or not set(ctx).issubset(df.columns):
        return None
    return entry["model"].predict(df[list(ctx)].to_numpy(dtype=np.float64))


@dataclass
class FeaturePlan:
    variable_context: bool
    columns: list  # final, ordered sensor column list every unit gets aligned to
    fill_values: dict  # column -> fill value (used by "zero"/"mean"/"median", and as the final fallback)
    vc_fill_strategy: str = "zero"
    reg_ctx_strategy: str = "global"
    numeric_cols: list = field(default_factory=list)  # only populated for "context_regression"
    global_reg_context: tuple = ()
    global_reg_models: dict = field(default_factory=dict)
    per_ctx_reg_models: dict = field(default_factory=dict)


def build_feature_plan(train_dfs, variable_context, vc_fill_strategy, drop_columns=(), reg_ctx_strategy="global"):
    """Built ONCE from the train split, then reused (unchanged) to align
    val/calibration/test so every split shares the same feature space."""
    per_unit_cols = [sensor_columns(df, drop_columns) for df in train_dfs]

    if not variable_context:
        common = set(per_unit_cols[0])
        for cols in per_unit_cols[1:]:
            common &= set(cols)
        if not common:
            raise ValueError("No sensor columns are common to every training unit; use --variable_context.")
        return FeaturePlan(variable_context=False, columns=sorted(common), fill_values={})

    schema = sorted(set().union(*per_unit_cols))
    always_features = set(schema)
    for cols in per_unit_cols:
        always_features &= set(cols)
    variable_cols = sorted(set(schema) - always_features)
    bool_cols = _bool_columns(train_dfs, schema)

    if vc_fill_strategy in ("mean", "median"):
        fill_values = {}
        for col in schema:
            if col in bool_cols:
                # Bool columns always fill with 0.0, never a mean/median.
                fill_values[col] = 0.0
                continue
            values = pd.concat([df[col] for df in train_dfs if col in df.columns], ignore_index=True).dropna()
            fill_values[col] = float(values.median() if vc_fill_strategy == "median" else values.mean())
        return FeaturePlan(variable_context=True, columns=schema, fill_values=fill_values, vc_fill_strategy=vc_fill_strategy)

    if vc_fill_strategy == "context_regression":
        numeric_cols = sorted(set(schema) - bool_cols)
        global_context = tuple(sorted(always_features & set(numeric_cols)))
        if reg_ctx_strategy == "global":
            global_models = _fit_global_regression_models(train_dfs, variable_cols, global_context, bool_cols)
            per_ctx_models = {}
        else:
            global_models = {}
            per_ctx_models = _fit_per_ctx_regression_models(train_dfs, variable_cols, numeric_cols, bool_cols)
        return FeaturePlan(
            variable_context=True, columns=schema, fill_values={col: 0.0 for col in schema},
            vc_fill_strategy=vc_fill_strategy, reg_ctx_strategy=reg_ctx_strategy, numeric_cols=numeric_cols,
            global_reg_context=global_context, global_reg_models=global_models, per_ctx_reg_models=per_ctx_models,
        )

    fill_values = {col: 0.0 for col in schema}  # "zero"
    return FeaturePlan(variable_context=True, columns=schema, fill_values=fill_values, vc_fill_strategy=vc_fill_strategy)


def align_unit(df, plan, add_missing_mask_features):
    """Reindex one unit's dataframe to `plan.columns`. Returns
    (x: float32 [T, F], feature_names: list[str]).

    A column entirely absent from this unit is filled with
    `plan.fill_values[col]`, or a context-regression prediction under that
    strategy (falling back to 0.0). Any remaining NaN -- internal gaps in a
    column that IS present -- is always filled with plain 0.0 regardless of
    strategy."""
    present_cols = [c for c in plan.columns if c in df.columns]
    missing_cols = [c for c in plan.columns if c not in df.columns]

    aligned = df.reindex(columns=plan.columns)
    for col in missing_cols:
        predicted = _predict_missing(df, col, plan) if plan.vc_fill_strategy == "context_regression" else None
        aligned[col] = predicted if predicted is not None else plan.fill_values.get(col, 0.0)
    aligned = aligned.fillna(0.0)  # catch-all for internal gaps in present_cols

    feature_names = list(plan.columns)

    if add_missing_mask_features:
        # One <col>_missing flag per schema column (1.0 = present, 0.0 = filled
        # in) -- every unit gets the same feature count so batches can stack.
        for col in present_cols:
            aligned[f"{col}_missing"] = 1.0
        for col in missing_cols:
            aligned[f"{col}_missing"] = 0.0
        feature_names = feature_names + [f"{c}_missing" for c in plan.columns]

    x = aligned[feature_names].to_numpy(dtype=np.float32)
    return x, feature_names


@dataclass
class ScalerState:
    scaler: object  # fitted StandardScaler, or None if no numeric columns were found
    numeric_idx: list  # column indices into the aligned feature vector that get scaled


def detect_numeric_columns(aligned_arrays, feature_names):
    """A column is boolean (left unscaled) iff every value across every
    given array is 0 or 1, ignoring NaN. Returns the indices of the
    remaining (numeric) columns, i.e. the ones that actually get scaled."""
    stacked = np.concatenate(aligned_arrays, axis=0)
    numeric_idx = []
    for j in range(len(feature_names)):
        col = stacked[:, j]
        col = col[~np.isnan(col)]
        is_bool = col.size == 0 or np.isin(col, [0.0, 1.0]).all()
        if not is_bool:
            numeric_idx.append(j)
    return numeric_idx


def fit_split_scaler(data_root, dataset, split, plan, args):
    """Aligns every unit of `split` to `plan`, fits one scaler on its
    numeric columns (calibration split, not train)."""
    sampling_minutes = getattr(args, "sampling_minutes", DEFAULT_SAMPLING_MINUTES)
    eval_label = getattr(args, "eval_label", DEFAULT_EVAL_LABEL)
    units = discover_units(data_root, dataset, split, sampling_minutes, eval_label)
    aligned, feature_names = [], None
    for _, _, loader in units:
        x, feature_names = align_unit(loader(), plan, args.add_missing_mask_features)
        aligned.append(x)

    numeric_idx = detect_numeric_columns(aligned, feature_names)
    scaler = None
    if numeric_idx:
        scaler = StandardScaler()
        scaler.fit(np.concatenate([a[:, numeric_idx] for a in aligned], axis=0))
    return ScalerState(scaler=scaler, numeric_idx=numeric_idx)


def apply_scaler(x, scaler_state):
    """Transforms only the numeric columns; boolean columns pass through
    unscaled, matching the original pipeline's behaviour."""
    if scaler_state is None or scaler_state.scaler is None:
        return x
    x = x.copy()
    x[:, scaler_state.numeric_idx] = scaler_state.scaler.transform(x[:, scaler_state.numeric_idx])
    return np.nan_to_num(x, nan=0.0)


def _contiguous_runs(segment_ids):
    """Index ranges [start, end) where `segment_ids` stays constant -- i.e.
    real, gap-free stretches of a unit's timeline. A tumbling window is never
    built across a run boundary."""
    runs = []
    start = 0
    for i in range(1, len(segment_ids)):
        if segment_ids[i] != segment_ids[i - 1]:
            runs.append((start, i))
            start = i
    runs.append((start, len(segment_ids)))
    return runs


class WindowDataset(Dataset):
    """Tumbling (non-overlapping by default, via `step`) windows over each
    unit's timeline; `unit_idx` doubles as the `affiliation_seg` segment id.

    `unit_segment_ids`, if given, splits each unit into runs of constant
    `segment_id` so a window never spans a gap. `unit_drop_signal`, if
    given, skips any window where it's True anywhere inside (see
    `build_split`'s `--drop_anomalies`/`--drop_test_off_windows`)."""

    def __init__(self, unit_x, unit_y, unit_ids, seq_len, step,
                 unit_segment_ids=None, unit_drop_signal=None):
        self.unit_x = unit_x
        self.unit_y = unit_y
        self.unit_ids = unit_ids  # list[(store_id, unit_id)]
        self.seq_len = seq_len
        self.index = []  # (unit_idx, start)
        for i, x in enumerate(unit_x):
            segment_ids = unit_segment_ids[i] if unit_segment_ids is not None else np.zeros(len(x), dtype=np.int64)
            drop_signal = unit_drop_signal[i] if unit_drop_signal is not None else None
            for run_start, run_end in _contiguous_runs(segment_ids):
                for start in range(run_start, run_end - seq_len + 1, step):
                    if drop_signal is not None and drop_signal[start:start + seq_len].any():
                        continue
                    self.index.append((i, start))
        if not self.index:
            raise ValueError(f"No windows fit (seq_len={seq_len}) in any unit of this split.")

    def __len__(self):
        return len(self.index)

    def __getitem__(self, idx):
        unit_idx, start = self.index[idx]
        end = start + self.seq_len
        return {
            "x": torch.from_numpy(self.unit_x[unit_idx][start:end]),
            "y": torch.from_numpy(self.unit_y[unit_idx][start:end]),
            "unit_idx": unit_idx,
        }


def build_split(data_root, dataset, split, plan, args, scaler_state=None, filter_role=None):
    """`filter_role or split in {"train", "val"}` + `args.drop_anomalies`: drops windows
    with any active `Alarm`/`Alarm Operation Off` point.
    `filter_role or split in {"calibration", "test"}` + `args.drop_test_off_windows`: drops
    windows with an active `Alarm Operation Off` point (an off unit has no
    meaningful temperature alarm to evaluate against).
    `filter_role` overrides which filter applies when the calibration split is read
    from a differently-named directory (see run.py's --calibration_split).
    `scaler_state`, if given, is applied after alignment."""
    sampling_minutes = getattr(args, "sampling_minutes", DEFAULT_SAMPLING_MINUTES)
    eval_label = getattr(args, "eval_label", DEFAULT_EVAL_LABEL)
    units = discover_units(data_root, dataset, split, sampling_minutes, eval_label)
    unit_x, unit_y, unit_ids = [], [], []
    unit_segment_ids, unit_drop_signal = [], []
    feature_names = None
    role = filter_role or split
    filter_train = role in ("train", "val") and getattr(args, "drop_anomalies", False)
    filter_test = role in ("calibration", "test") and getattr(args, "drop_test_off_windows", False)
    for store_id, unit_id, loader in units:
        df = loader()
        x, names = align_unit(df, plan, args.add_missing_mask_features)
        feature_names = names
        x = apply_scaler(x, scaler_state)
        unit_x.append(x)
        unit_y.append(df[ALARM_COLUMNS].to_numpy(dtype=np.float32))
        unit_ids.append((store_id, unit_id))

        unit_segment_ids.append(
            df[SEGMENT_ID_COLUMN].to_numpy() if SEGMENT_ID_COLUMN in df.columns
            else np.zeros(len(df), dtype=np.int64)
        )
        operation_off = (
            df[OPERATION_OFF_COLUMN].to_numpy(dtype=bool) if OPERATION_OFF_COLUMN in df.columns
            else np.zeros(len(df), dtype=bool)
        )
        if filter_train:
            alarm = df[ALARM_COLUMNS[0]].to_numpy(dtype=bool)
            unit_drop_signal.append(alarm | operation_off)
        elif filter_test:
            unit_drop_signal.append(operation_off)
        else:
            unit_drop_signal.append(None)

    dataset_obj = WindowDataset(unit_x, unit_y, unit_ids, args.seq_len, args.step,
                                 unit_segment_ids=unit_segment_ids, unit_drop_signal=unit_drop_signal)
    return dataset_obj, feature_names

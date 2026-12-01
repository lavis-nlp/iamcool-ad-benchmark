"""Anomaly-detection metrics, matching the open TSB-UAD / TSB-AD benchmark
family:
  - point-adjusted F1 (point-to-segment rule, see CLAUDE.md; introduced by
    Xu et al., "Unsupervised Anomaly Detection via Variational Auto-Encoder
    for Seasonal KPIs in Web Applications" (Donut), WWW 2018 -- also used,
    unmodified, by Anomaly-Transformer/Time-Series-Library). Segment-
    boundary-aware when `segment_ids` is given (see
    `compute_anomaly_segments_within_groups`), same fix as the original
    pipeline's own `eval_functions/utils.py`.
  - affiliation precision/recall/F1 (Huet et al., "Local Evaluation of Time
    Series Anomaly Detection Algorithms", KDD 2022) -- vendored, unmodified,
    in `affiliation/`.
  - affiliation_seg: the same affiliation metric computed per real,
    contiguous segment (e.g. per unit) instead of on one blindly concatenated
    array, avoiding false temporal proximity between unrelated segments.
  - threshold-free AUC-ROC/AUC-PR and VUS-ROC/VUS-PR (Paparrizos et al.,
    "Volume Under the Surface", VLDB 2022, TSB-UAD) -- vendored, unmodified,
    in `auc_vus/`.
"""

import numpy as np

from .affiliation.affiliation_metrics import affiliation_precision, affiliation_recall
from .affiliation.generics import convert_vector_to_events
from .auc_vus.metrics import metricor


def compute_anomaly_segments(gt):
    """Contiguous (start, end) index ranges where `gt` is True. Boundary-
    unaware: if `gt` pools more than one real segment (e.g. several units
    concatenated into one array), a True run spanning the artificial seam
    between them is merged into one fake segment. Use
    `compute_anomaly_segments_within_groups` instead whenever that's
    possible -- see its docstring."""
    gt = np.asarray(gt).astype(bool)
    segments = []
    in_seg = False
    start = 0
    for i, v in enumerate(gt):
        if v and not in_seg:
            start, in_seg = i, True
        elif not v and in_seg:
            segments.append((start, i))
            in_seg = False
    if in_seg:
        segments.append((start, len(gt)))
    return segments


def compute_anomaly_segments_within_groups(gt, group_ids):
    """Like `compute_anomaly_segments`, but never lets a contiguous True run
    cross a boundary between different `group_ids` values (e.g. one id per
    unit, see `evaluate_scores`/`run.py`'s `repeat_unit_ids`) -- prevents
    point-adjustment from merging a real anomaly segment that happens to end
    right where a different unit's begins, once concatenated into one pooled
    array for combined evaluation/calibration. Ported from the original
    pipeline's own fix for this exact bug (`eval_functions/utils.py`'s
    function of the same name)."""
    gt = np.asarray(gt).astype(bool)
    group_ids = np.asarray(group_ids)
    if len(gt) != len(group_ids):
        raise ValueError("gt and group_ids must have the same length")

    segments = []
    in_seg = False
    start = 0
    for i in range(len(gt)):
        if i > 0 and group_ids[i] != group_ids[i - 1] and in_seg:
            segments.append((start, i))
            in_seg = False
        if gt[i] and not in_seg:
            start, in_seg = i, True
        elif not gt[i] and in_seg:
            segments.append((start, i))
            in_seg = False
    if in_seg:
        segments.append((start, len(gt)))
    return segments


def _point2point(pred, gt):
    pred = pred.astype(int)
    gt = gt.astype(int)
    TP = int(np.sum(pred * gt))
    TN = int(np.sum((1 - pred) * (1 - gt)))
    FP = int(np.sum(pred * (1 - gt)))
    FN = int(np.sum((1 - pred) * gt))
    precision = TP / (TP + FP + 1e-12)
    recall = TP / (TP + FN + 1e-12)
    f1 = 2 * precision * recall / (precision + recall + 1e-12)
    return {"f1": f1, "precision": precision, "recall": recall, "TP": TP, "TN": TN, "FP": FP, "FN": FN}


def point_adjusted_metrics(energy, gt, threshold, segment_ids=None):
    """Point-to-segment rule: if any point inside a ground-truth anomaly
    window is flagged, the whole window counts as detected. Ref: Xu et al.,
    "Unsupervised Anomaly Detection via Variational Auto-Encoder for
    Seasonal KPIs in Web Applications" (Donut), WWW 2018 -- the paper calls
    it just "a simple strategy" (Sec. 4.2), not "point-adjustment"; that name
    and this exact rule were later adopted unmodified by Anomaly-Transformer
    (https://github.com/thuml/Anomaly-Transformer) and Time-Series-Library.

    `segment_ids`, if given, uses `compute_anomaly_segments_within_groups`
    instead of the boundary-unaware `compute_anomaly_segments` -- required
    whenever `gt` pools more than one unit/segment into one array (every
    "combined" evaluation call does); omit it only when `gt` is genuinely
    one real, contiguous segment."""
    energy = np.asarray(energy)
    gt = np.asarray(gt).astype(bool)
    pred = energy > threshold
    adjusted = pred.copy()
    segments = (
        compute_anomaly_segments_within_groups(gt, segment_ids)
        if segment_ids is not None else compute_anomaly_segments(gt)
    )
    for s, e in segments:
        if adjusted[s:e].any():
            adjusted[s:e] = True
    return _point2point(adjusted, gt)


def affiliation_metrics(energy, gt, threshold):
    """Plain affiliation precision/recall/F1 on one contiguous array. Pass
    one real segment (e.g. one unit) at a time -- see `affiliation_seg_metrics`
    for the version safe to call across several concatenated segments. Ref:
    Huet et al., "Local Evaluation of Time Series Anomaly Detection
    Algorithms", KDD 2022 -- https://github.com/ahstat/affiliation-metrics-py
    (vendored, unmodified, in evaluation/affiliation/)."""
    pred = (np.asarray(energy) > threshold).astype(int)
    gt = np.asarray(gt).astype(int)
    if len(convert_vector_to_events(gt)) == 0:
        return {"f1": None, "precision": None, "recall": None}
    precision = affiliation_precision(gt, pred, energy)
    recall = affiliation_recall(gt, pred, energy)
    # affiliation_precision is NaN ("precision of no predictions") when this
    # segment made zero predictions anywhere -- treat as worst case (0.0).
    if precision != precision:
        precision = 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    return {"f1": f1, "precision": precision, "recall": recall}


def affiliation_seg_metrics(energy, gt, threshold, segment_ids):
    """Segment-aware affiliation: run `affiliation_metrics` once per real
    segment in `segment_ids` (e.g. one id per unit), then combine the
    per-segment precision/recall into one weighted average (weighted by that
    segment's own GT event count, since each segment's precision/recall is
    itself already an average over its events). This project's own
    extension of Huet et al.'s affiliation metric (see `affiliation_metrics`
    above for the reference) -- not itself from any paper."""
    energy = np.asarray(energy)
    gt = np.asarray(gt).astype(bool)
    segment_ids = np.asarray(segment_ids)

    weighted_p = weighted_r = total_events = 0.0
    for sid in np.unique(segment_ids):
        mask = segment_ids == sid
        seg_gt, seg_energy = gt[mask], energy[mask]
        n_events = len(convert_vector_to_events(seg_gt.astype(int)))
        if n_events == 0:
            continue
        m = affiliation_metrics(seg_energy, seg_gt, threshold)
        if m["precision"] is None:
            continue
        weighted_p += m["precision"] * n_events
        weighted_r += m["recall"] * n_events
        total_events += n_events

    if total_events == 0:
        return {"f1": None, "precision": None, "recall": None}
    precision = weighted_p / total_events
    recall = weighted_r / total_events
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    return {"f1": f1, "precision": precision, "recall": recall}


def auc_vus_metrics(energy, gt, sliding_window=100, thre=250):
    """Threshold-free AUC-ROC/AUC-PR + VUS-ROC/VUS-PR, independent of any
    calibrated threshold. Ref: Paparrizos et al., "Volume Under the Surface:
    A New Accuracy Evaluation Measure for Time-Series Anomaly Detection",
    VLDB 2022 (TSB-UAD) -- https://github.com/TheDatumOrg/TSB-UAD (vendored,
    unmodified, in evaluation/auc_vus/)."""
    energy = np.asarray(energy, dtype=float)
    gt = np.asarray(gt).astype(int)
    grader = metricor()
    result = {
        "AUC_ROC": grader.metric_AUC(gt, energy),
        "AUC_PR": grader.metric_PR(gt, energy),
    }
    r_auc_roc, r_auc_pr, _, _, _ = grader.RangeAUC(labels=gt, score=energy, window=sliding_window, plot_ROC=True)
    result["R_AUC_ROC"] = r_auc_roc
    result["R_AUC_PR"] = r_auc_pr
    _, _, _, _, vus_roc, vus_pr = grader.RangeAUC_volume_opt(
        labels_original=gt, score=energy, windowSize=2 * sliding_window, thre=thre
    )
    result["VUS_ROC"] = vus_roc
    result["VUS_PR"] = vus_pr
    return result


def evaluate_scores(energy, gt, threshold, segment_ids=None):
    """All metrics for one (energy, gt) pair at the given threshold.
    `segment_ids`: one id per real, contiguous segment (e.g. per unit) for
    `affiliation_seg`; defaults to treating the whole array as one segment."""
    energy = np.asarray(energy)
    gt = np.asarray(gt)
    if segment_ids is None:
        segment_ids = np.zeros(len(gt), dtype=int)
    return {
        "threshold": float(threshold),
        "point_adjusted": point_adjusted_metrics(energy, gt, threshold, segment_ids=segment_ids),
        "affiliation": affiliation_metrics(energy, gt, threshold),
        "affiliation_seg": affiliation_seg_metrics(energy, gt, threshold, segment_ids),
        "auc_vus": auc_vus_metrics(energy, gt),
    }

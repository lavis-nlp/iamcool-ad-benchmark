"""Threshold selection, computed on the clean `calibration` split only (never
on `test`, to avoid leakage).

- `ratio`: top `anomaly_ratio` percent of the calibration scores (Xu et al. /
  Anomaly-Transformer / Time-Series-Library convention) -- needs a roughly
  known contamination rate.
- `calibrated` (default): the threshold that maximizes point-adjusted F1 on
  the calibration split -- a real calibration step, not just a fixed
  formula. Vectorized sweep over segment-max and normal-point energies only
  (no step-size tuning needed), equivalent to trying every candidate
  threshold but without the O(n^2) loop.
- `pointwise`: the threshold that maximizes plain pointwise F1 on the
  calibration split -- no segment/point-adjustment at all, every point
  scored independently. Useful as a point of comparison against the
  point-adjusted `calibrated` mode, which is more lenient per anomaly
  segment.
"""

import numpy as np

from .metrics import compute_anomaly_segments, compute_anomaly_segments_within_groups


def ratio_threshold(calibration_scores, anomaly_ratio):
    return float(np.percentile(np.asarray(calibration_scores), 100 - anomaly_ratio))


def calibrated_threshold(calibration_scores, calibration_labels, anomaly_ratio, segment_ids=None):
    """`segment_ids`, if given (e.g. one id per unit), stops a segment from
    crossing the boundary between two concatenated units/segments in the
    pooled calibration array -- same fix as `point_adjusted_metrics`."""
    energy = np.asarray(calibration_scores)
    gt = np.asarray(calibration_labels).astype(bool)

    segments = (
        compute_anomaly_segments_within_groups(gt, segment_ids)
        if segment_ids is not None else compute_anomaly_segments(gt)
    )
    if not segments:
        return ratio_threshold(energy, anomaly_ratio)

    seg_max = np.array([energy[s:e].max() for s, e in segments])
    seg_len = np.array([e - s for s, e in segments])
    order = np.argsort(-seg_max)
    seg_max, seg_len = seg_max[order], seg_len[order]
    tp_cum = np.cumsum(seg_len)
    total_pos = tp_cum[-1]

    normal_sorted = np.sort(energy[~gt])
    fp = len(normal_sorted) - np.searchsorted(normal_sorted, seg_max, side="left")

    precision = tp_cum / (tp_cum + fp + 1e-12)
    recall = tp_cum / (total_pos + 1e-12)
    f1 = 2 * precision * recall / (precision + recall + 1e-12)
    best = int(np.argmax(f1))
    return float(seg_max[best])


def pointwise_threshold(calibration_scores, calibration_labels, anomaly_ratio):
    """Threshold maximizing plain pointwise F1 -- no segment/point-adjustment,
    every point in the calibration split scored independently."""
    energy = np.asarray(calibration_scores)
    gt = np.asarray(calibration_labels).astype(bool)

    total_pos = int(gt.sum())
    if total_pos == 0:
        return ratio_threshold(energy, anomaly_ratio)

    order = np.argsort(-energy)
    energy_sorted, gt_sorted = energy[order], gt[order]
    tp_cum = np.cumsum(gt_sorted)
    fp_cum = np.cumsum(~gt_sorted)

    # Only evaluate at score-change boundaries (ties share one threshold).
    change_points = np.where(np.diff(energy_sorted, prepend=np.inf))[0]
    tp, fp = tp_cum[change_points], fp_cum[change_points]

    precision = tp / (tp + fp + 1e-12)
    recall = tp / (total_pos + 1e-12)
    f1 = 2 * precision * recall / (precision + recall + 1e-12)
    best = int(np.argmax(f1))
    return float(energy_sorted[change_points[best]])


def select_threshold(mode, calibration_scores, calibration_labels, anomaly_ratio, segment_ids=None):
    if mode == "ratio":
        return ratio_threshold(calibration_scores, anomaly_ratio)
    if mode == "calibrated":
        return calibrated_threshold(calibration_scores, calibration_labels, anomaly_ratio, segment_ids=segment_ids)
    if mode == "pointwise":
        return pointwise_threshold(calibration_scores, calibration_labels, anomaly_ratio)
    raise ValueError(f"Unknown threshold_mode '{mode}', expected 'ratio', 'calibrated', or 'pointwise'.")

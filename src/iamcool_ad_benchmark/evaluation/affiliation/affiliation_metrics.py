# Source (direct copy, affiliation_* wrappers only): https://github.com/decisionintelligence/MindTS/blob/main/ts_benchmark/evaluation/metrics/classification_metrics_label.py
# Original implementation: affiliation-metrics-py (Huet et al., "Local Evaluation of Time Series
#   Anomaly Detection Algorithms", KDD 2022) - https://github.com/ahstat/affiliation-metrics-py
# The `another` parameter mirrors MindTS's shared metric-function signature (actual, predicted,
#   another=raw score array, **kwargs) used across its metric registry; unused by affiliation metrics.

import numpy as np
from sklearn import metrics

from .generics import convert_vector_to_events
from .metrics import pr_from_events



def affiliation_f(actual: np.ndarray, predicted: np.ndarray, another: np.ndarray, **kwargs):
    events_pred = convert_vector_to_events(predicted)
    events_label = convert_vector_to_events(actual)
    Trange = (0, len(predicted))

    result = pr_from_events(events_pred, events_label, Trange)
    P = result['precision']
    R = result['recall']
    F = 2 * P * R / (P + R)

    return F

def affiliation_precision(actual: np.ndarray, predicted: np.ndarray, another: np.ndarray, **kwargs):
    events_pred = convert_vector_to_events(predicted)
    events_label = convert_vector_to_events(actual)
    Trange = (0, len(predicted))

    result = pr_from_events(events_pred, events_label, Trange)
    P = result['precision']
    R = result['recall']
    F = 2 * P * R / (P + R)

    return P

def affiliation_recall(actual: np.ndarray, predicted: np.ndarray, another: np.ndarray, **kwargs):
    events_pred = convert_vector_to_events(predicted)
    events_label = convert_vector_to_events(actual)
    Trange = (0, len(predicted))

    result = pr_from_events(events_pred, events_label, Trange)
    P = result['precision']
    R = result['recall']
    F = 2 * P * R / (P + R)

    return R
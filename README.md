# iamcool-ad-benchmark

A minimal, reproducible benchmark for multivariate time-series anomaly
detection on refrigeration sensor data with variable sensor availability
across units. Compares several model architectures under one identical
train/test/evaluation protocol, on CSV data (the format of the companion
`iamcool-ad` dataset) — no live database or internal data pipeline required.

> See [`README_full.md`](README_full.md) for the complete documentation
> (every CLI flag, fill strategy, and the full references list) — this
> file covers just what's needed to get running.

> **Dataset: IAMCOOL-AD.** Public, downloadable from
> https://huggingface.co/datasets/lavis-nlp/IAMCOOL-AD — see "Quick start
> (real data)" below and `data/README.md` for the feature/column breakdown.

> **Model architectures are not included.** See
> `src/iamcool_ad_benchmark/models/README.md` and `NOTICE.md` — every listed
> architecture is a placeholder that must be integrated before you can
> train/test it. `ExampleAutoencoder` is the one exception (original code,
> not a reproduction of any paper), included so the pipeline runs end-to-end
> out of the box.

## Installation

Library code lives under `src/iamcool_ad_benchmark/`; install it (editable)
so `run.py` at the repo root can import it:

```bash
pip install -e .
```

## Quick start (no real data needed)

```bash
python examples/make_toy_dataset.py --out data/toy
python run.py --is_training 1 --model ExampleAutoencoder --data toy --root_path data/toy
```

This trains, tests, and writes `results/ExampleAutoencoder/<setting>/metrics.json`.

## Quick start (real data)

```bash
python examples/download_dataset.py --out data
python run.py --is_training 1 --model ExampleAutoencoder \
    --data IAMCOOL-AD --root_path data --variable_context
```

Downloads the real **IAMCOOL-AD** dataset from Hugging Face into the layout
`data_loader.py` expects directly, no conversion step. `--variable_context`
is needed here since real units have different sensor sets (see below).

## Data format

See `data/README.md` for the full dataset description. In short: one CSV
per `(split, store_id, unit_id)`, with a `timestamp` column, sensor
columns, and a single `Alarm` ground-truth label column. The downloaded
IAMCOOL-AD dataset is used as-is, no conversion step — see `discover_units`
in `data_loader.py` for the exact column mapping.

## Running a real model

1. Integrate the architecture (see `src/iamcool_ad_benchmark/models/README.md`).
2. `bash scripts/train_<Model>.sh <root_path> <dataset> [model_id]`
3. `bash scripts/test_<Model>.sh <root_path> <dataset> [model_id]`

`TimesFM`, `TimeRCD`, `TimeRadar`, and `DADA` are zero-shot/frozen models —
only a `test_<name>.sh` script exists for them, no training step.
`AnomalyTransformer` needs a model-specific loss change too (its own
training objective isn't plain reconstruction MSE) — see `README_full.md`.

## Key options

- `--variable_context` + `--vc_fill_strategy {zero, mean, median,
  context_regression}`: align units with different sensor sets to one
  shared schema instead of only keeping common sensors.
- `--no_scaling`: disable the default `StandardScaler` (fit on the
  calibration split).
- `--drop_anomalies` / `--drop_test_off_windows`: window-level filtering on
  the real dataset (no-op on the toy dataset).
- `--eval_label {Alarm Temp, Alarm Operation Off + Temp}`: which column is
  the evaluation ground truth.
- `--threshold_mode {ratio, calibrated, pointwise}` (`calibrated` default):
  how the detection threshold is chosen on the calibration split.

Full explanation of each option (defaults, fallback behavior, what each
fill strategy actually does) is in `README_full.md`.

## Evaluation

Metrics match the open TSB-UAD / TSB-AD anomaly-detection benchmark family
(full references in `README_full.md`):

- **Point-adjusted precision/recall/F1** — point-to-segment rule, segment-
  boundary-aware across pooled units.
- **Affiliation precision/recall/F1** and its segment-aware variant
  (`affiliation_seg`).
- **Threshold-free AUC-ROC / AUC-PR / VUS-ROC / VUS-PR**.

Evaluation always pools every unit into one threshold and one set of
metrics (`metrics.json`'s `"combined"` key).

## Output

`results/<model>/<setting>/`: `train.log`, `metrics.json`, `config.json`,
`scores_test.npy`, `labels_test.npy`. No experiment tracker (wandb etc.) is
used.

## Domain notes

- Defrost cycles cause regular temperature spikes — normal, not anomalous.
- Each unit has its own valid temperature range; values outside it are
  anomalous.
- `store_id` + `unit_id` uniquely identifies a unit.

## References

### Model architectures

- **AnomalyTransformer** — Xu et al., "Anomaly Transformer: Time Series
  Anomaly Detection with Association Discrepancy", ICLR 2022
  (arXiv:2110.02642). Repo: https://github.com/thuml/Anomaly-Transformer
- **FEDformer** — Zhou, Ma, Wen, Wang, Sun, Jin, "FEDformer: Frequency
  Enhanced Decomposed Transformer for Long-term Series Forecasting", ICML
  2022 (arXiv:2201.12740). Original repo:
  https://github.com/MAZiqing/FEDformer — adapted here via
  https://github.com/thuml/Time-Series-Library (TSL), the repository this
  package's training/evaluation structure was originally adapted from.
- **S4** — Gu, Goel, Ré, "Efficiently Modeling Long Sequences with
  Structured State Spaces", ICLR 2022, Oral (arXiv:2111.00396). Repo:
  https://github.com/state-spaces/s4
- **CATCH** — Wu et al., "CATCH: Channel-Aware Multivariate Time Series
  Anomaly Detection via Frequency Patching", ICLR 2025 (arXiv:2410.12261).
  Repo: https://github.com/decisionintelligence/CATCH
- **GinAR** — Yu, Wang, Shao, et al., "GinAR: An End-To-End Multivariate
  Time Series Forecasting Model Suitable for Variable Missing", KDD 2024
  (arXiv:2405.11333). Repo: https://github.com/GestaltCogTeam/GinAR
- **TimesNet** — Wu, Hu, Liu, Zhou, Wang, Long, "TimesNet: Temporal
  2D-Variation Modeling for General Time Series Analysis", ICLR 2023
  (arXiv:2210.02186). Repo: https://github.com/thuml/TimesNet — also
  included in https://github.com/thuml/Time-Series-Library.
- **Autoformer** — Wu, Xu, Wang, Long, "Autoformer: Decomposition
  Transformers with Auto-Correlation for Long-Term Series Forecasting",
  NeurIPS 2021 (arXiv:2106.13008). Repo: https://github.com/thuml/Autoformer
  — also included in https://github.com/thuml/Time-Series-Library.
- **DADA** — Shentu, Li, et al., "Towards a General Time Series Anomaly
  Detector with Adaptive Bottlenecks and Dual Adversarial Decoders", ICLR
  2025 (arXiv:2405.15273). Zero-shot/frozen (like TimesFM/TimeRCD/TimeRadar
  above). Repo: https://github.com/decisionintelligence/DADA
- **TimesFM** — Das, Kong, Sen, Zhou, "A decoder-only foundation model for
  time-series forecasting", ICML 2024 (arXiv:2310.10688). This package
  targets **TimesFM 3**: Jain & Sen, Google Research blog, Aug 2026
  (https://research.google/blog/timesfm-3-a-zero-shot-foundation-model-for-multivariate-forecasting/
  — no peer-reviewed paper yet). Weights:
  https://huggingface.co/google/timesfm-3.0-pytorch. Repo:
  https://github.com/google-research/timesfm
- **TimeRCD** — Lan, Le, Li, et al., "Towards Foundation Models for
  Zero-Shot Time Series Anomaly Detection: Leveraging Synthetic Data and
  Relative Context Discrepancy" (arXiv:2509.21190). Repo:
  https://github.com/thu-sail-lab/Time-RCD
- **TimeRadar** — He, Qiao, Chen, Yi, Pang, "TimeRadar: A Domain-Rotatable
  Foundation Model for Time Series Anomaly Detection" (arXiv:2602.19068).
  Repo: https://github.com/mala-lab/TimeRadar (no accessible public
  checkpoint/license found at time of writing — verify before use).

`ExampleAutoencoder` is the only architecture actually included; it is
original code written for this package, not a reproduction of any paper.
See `src/iamcool_ad_benchmark/models/README.md` for integration steps.

### Evaluation protocol

This package's evaluation protocol is modeled on:

- Xu et al., "Unsupervised Anomaly Detection via Variational Auto-Encoder
  for Seasonal KPIs in Web Applications" (Donut), WWW 2018 — introduces the
  point-adjustment protocol (Sec. 4.2; the paper itself calls it just "a
  simple strategy", not "point-adjustment" — that name, and the rule
  unchanged, were adopted later by Anomaly Transformer and
  thuml/Time-Series-Library, see above).
- Huet et al., "Local Evaluation of Time Series Anomaly Detection
  Algorithms", KDD 2022 — affiliation precision/recall/F1
  (https://github.com/ahstat/affiliation-metrics-py; vendored, unmodified,
  in `src/iamcool_ad_benchmark/evaluation/affiliation/`).
- Paparrizos et al., "Volume Under the Surface: A New Accuracy Evaluation
  Measure for Time-Series Anomaly Detection", VLDB 2022 (TSB-UAD) —
  VUS-ROC/VUS-PR (https://github.com/TheDatumOrg/TSB-UAD; vendored,
  unmodified, in `src/iamcool_ad_benchmark/evaluation/auc_vus/`).

## Scope

This package is a minimized, standalone extraction of a larger internal
pipeline: variable-context and defrost-awareness handling are kept, while
proprietary/experimental surface (the live data connection, logging
infrastructure, per-model special-casing) is left out. See `README_full.md`
for the full references list (every model architecture + the evaluation
protocol's sources).

# Data layout

> **Dataset:** https://huggingface.co/datasets/lavis-nlp/IAMCOOL-AD (public) —
> download it with:
>
> ```bash
> python examples/download_dataset.py --out data
> # -> data/IAMCOOL-AD/{train,val,test}/{data,label}/<store_id>/<unit_id>/...
> ```
>
> Then point `--root_path`/`--data` at the downloaded copy (e.g.
> `--root_path data --data IAMCOOL-AD`) — see "Downloading the real
> dataset" below.

## Dataset: IAMCOOL-AD

This package's real-data counterpart to the toy dataset is **IAMCOOL-AD**, a
real-world multivariate time-series anomaly detection dataset recorded from
commercial refrigerated display units (supermarket cabinets/freezers).

Summary:

| Property | Value |
|---|---|
| Entities | 36 stores, 166 `(store_id, unit_id)` pairs, identical across splits |
| Sampling interval | 5 minutes |
| Splits (temporal) | train: 2022-11 → 2024-03 · val: 2024-04 → 2024-08 · test: 2024-09 → 2025-07 |
| Datapoints | train 13,304,449 · val 7,259,743 · test 15,903,886 (36,468,078 total) |
| `Alarm Temp` rate | 0.337 % (train) · 0.356 % (val) · 0.381 % (test) |
| `Alarm Operation Off + Temp` rate | 0.417 % (train) · 0.519 % (val) · 1.187 % (test) |
| `Alarm Operation Off` rate | 0.084 % (train) · 0.172 % (val) · 0.811 % (test) |
| Sensor schemas | 20 distinct configurations across the 166 units (variable sensor sets, see below) |
| Labels | `Alarm Temp`, `Alarm Operation Off + Temp`, `Alarm Operation Off` |
| Ground truth used | `--eval_label`: `Alarm Temp` (default) or `Alarm Operation Off + Temp` |

### Features

35 raw sensor columns total across the export, split into:

- **21 "core" columns**, present in every file: `Cabinet Control Z+`,
  `Controller Blocked Z+`, `Cooling Z+`, `Corrected Evaporation Temp`,
  `Defrost Success +`, `Defrost Z+`, `Delta Return Air +`,
  `Delta Supply Air +`, `Inject Phase Z+`, `Min. Superheat Z+`,
  `MOP Active Z+`, `Overtemp`, `Pump Down Phase Z+`, `R1.+`, `R5.+`, `R6.+`,
  `Return Air +`, `SH Control Z+`, `Superheat Z+`, `Supply Air +`,
  `Upper Limit Z+ 24h Mean`.
- **14 optional columns**, present only on units with that sensor (the
  "variable sensor sets" mentioned above): `Delta Opt. Return Air +`,
  `Delta Opt. Supply Air +`, `Opt. Target Return Air Z+`,
  `Opt. Target Supply Air Z+`, `Undertemp`, `Delta t0`, `Room Temperature`,
  `Outdoor Temperature`, `Humidity`, `Delta Return Air + (addon)`,
  `R1.+ (addon)`, `Delta Opt. Rückluft+ (addon)`,
  `Delta Supply Air + (addon)`, `Delta Opt. Zuluft+ (addon)`.

Per-unit feature count therefore ranges from 21 (core only) to 35 (core +
every optional column). Naming convention: a `Z+` suffix marks a boolean
refrigeration-cycle state flag; a plain `+` suffix or `R<n>.+`/`Delta ...`
prefix marks a numeric sensor reading. Nothing here is hardcoded in
`data_loader.py` — every real column is picked up dynamically regardless of
name, so a sensor set this list doesn't mention still loads correctly.

## Data layout

```
<root_path>/<dataset>/<split>/<store_id>_<unit_id>.csv
```

- `splits`: `train`, `val`, `calibration` (clean data used only to pick the
  anomaly-score threshold, never seen by the model), `test`.
- Filename: `<store_id>_<unit_id>.csv` — one file per store/unit combination.
- Columns:
  - `timestamp`
  - sensor columns (numeric and boolean), names preserved as-is
  - `Alarm` — the single binary ground-truth label used for scoring
  - possibly other `Alarm`-prefixed columns from the raw export that are
    neither this label nor a real sensor (e.g. `Alarm (Temp. zu hoch)`,
    `Alarm (Temp. zu tief)`, `Alarm Gesamt`) — these are excluded from the
    feature set entirely via `run.py`'s `DROP_COLUMNS`, not fed into any
    model as if they were a sensor reading. Add any further such column
    there if your export includes more of them.
  - optional `Alarm Operation Off` — True while the unit's system was
    switched off; not a sensor, not the ground truth, used only by
    `--drop_anomalies`/`--drop_test_off_windows` (see the top-level
    `README.md`).
  - optional `segment_id` — marks real, gap-free stretches of a unit's
    timeline; a window is never built across a `segment_id` change.

Different units may have different sensor columns present. See
`--variable_context`/`--vc_fill_strategy` in the top-level `README.md` for
how that is handled.

Run `python examples/make_toy_dataset.py --out data/toy` to generate a tiny
synthetic dataset in this exact layout, for a quick smoke test with no real
data required.

## Downloading the real dataset

```bash
python examples/download_dataset.py --out data
```

Downloads the full IAMCOOL-AD dataset from
https://huggingface.co/datasets/lavis-nlp/IAMCOOL-AD into
`<out>/IAMCOOL-AD/`, in its own nested layout —
`<split>/data|label/<store_id>/<unit_id>/<start>_<end>_{x,y}.csv` — which
`data_loader.py` loads directly, no conversion step needed: it
auto-detects this layout per split and prepares it the same way the
original pipeline does (timestamp reconstruction, `Alarm`/`Alarm Operation
Off` derivation, per-segment `segment_id` tagging). Just point
`--root_path` at the parent of the downloaded folder and `--data` at its
name (`IAMCOOL-AD`), so `<root_path>/<data>/<split>/...` resolves to it —
see `discover_units` in `src/iamcool_ad_benchmark/data_loader.py` for the
exact column mapping and rationale.

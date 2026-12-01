"""Generates a tiny, synthetic CSV dataset in the layout data_loader.py
expects, for smoke-testing the pipeline without any real data. Not part of
the benchmark itself -- just a fixture generator.

    python examples/make_toy_dataset.py --out data/toy
"""

import argparse
import os

import numpy as np
import pandas as pd

SENSORS = ["R1", "R2", "Cool"]  # "Cool" dropped for unit_b to exercise --variable_context


def make_unit(n, seed, drop_cool=False, anomaly=False):
    rng = np.random.default_rng(seed)
    t = np.arange(n)
    timestamp = pd.date_range("2025-01-01", periods=n, freq="min")

    defrost = (t % 200 < 10).astype(float)  # periodic defrost spike, every ~3h20m
    r1 = -20.0 + 2.0 * np.sin(t / 50.0) + rng.normal(0, 0.3, n) + defrost * 5.0
    r2 = -18.0 + 1.5 * np.sin(t / 60.0 + 1) + rng.normal(0, 0.3, n) + defrost * 4.0
    cool = (t % 40 < 20).astype(float)

    alarm = np.zeros(n, dtype=bool)
    alarm_hoch = np.zeros(n, dtype=bool)
    alarm_tief = np.zeros(n, dtype=bool)
    if anomaly:
        s, e = n // 2, n // 2 + 30
        r1[s:e] += 8.0  # sustained deviation, NOT during defrost -> real anomaly
        alarm[s:e] = True
        alarm_hoch[s:e] = True

    data = {
        "timestamp": timestamp,
        "R1": r1,
        "R2": r2,
        "Defrost": defrost,
        "Alarm": alarm,
        "Alarm (Temp. zu hoch)": alarm_hoch,
        "Alarm (Temp. zu tief)": alarm_tief,
    }
    if not drop_cool:
        data["Cool"] = cool
    return pd.DataFrame(data)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="data/toy")
    p.add_argument("--dataset_name", default="toy")
    args = p.parse_args()

    units = {
        "train": [("store1", "1", 2000, False, False), ("store1", "2", 2000, True, False)],
        "val": [("store1", "1", 500, False, False), ("store1", "2", 500, True, False)],
        "calibration": [("store1", "1", 500, False, False), ("store1", "2", 500, True, False)],
        "test": [("store1", "1", 500, False, True), ("store1", "2", 500, True, True)],
    }

    for split, unit_specs in units.items():
        split_dir = os.path.join(args.out, args.dataset_name, split)
        os.makedirs(split_dir, exist_ok=True)
        for store_id, unit_id, n, drop_cool, anomaly in unit_specs:
            df = make_unit(n, seed=hash((split, store_id, unit_id)) % (2**31), drop_cool=drop_cool, anomaly=anomaly)
            df.to_csv(os.path.join(split_dir, f"{store_id}_{unit_id}.csv"), index=False)

    print(f"Wrote toy dataset to {os.path.join(args.out, args.dataset_name)}")


if __name__ == "__main__":
    main()

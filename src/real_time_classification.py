"""Predict on complete, non-overlapping windows from serial or a recording."""
import argparse
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from model_training import COLUMNS, MODEL


def extract(window):
    a = np.asarray(window, dtype=float)
    if a.shape != (20, 2) or not np.isfinite(a).all():
        raise ValueError("Expected 20 pairs of finite readings")
    values = [v for channel in a.T for v in
              (channel.mean(), channel.std(), np.ptp(channel))]
    return pd.DataFrame([values], columns=COLUMNS)


def predict(model, rows):
    window = []
    for row in rows:
        window.append(row)
        if len(window) == 20:
            print("Predicted class:", model.predict(extract(window))[0])
            window.clear()


def readings(device):
    while True:
        line = device.readline()
        if not line.endswith(b"\n"):
            continue
        pair = line.strip().split(b",")
        if len(pair) == 2:
            try:
                yield [int(x) for x in pair]
            except ValueError:
                continue


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--port")
    source.add_argument("--replay", type=Path)
    parser.add_argument("--baud", type=int, default=9600)
    parser.add_argument("--model", type=Path, default=MODEL)
    args = parser.parse_args()
    model = joblib.load(args.model)
    if args.replay:
        predict(model, pd.read_csv(args.replay)[["data1", "data2"]].to_numpy())
    else:
        import serial
        with serial.Serial(args.port, args.baud, timeout=1) as device:
            try:
                predict(model, readings(device))
            except KeyboardInterrupt:
                pass

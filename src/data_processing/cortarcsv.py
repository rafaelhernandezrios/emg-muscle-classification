"""Write aligned copies of raw recordings without modifying the originals."""
from pathlib import Path
import argparse
import pandas as pd

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    folder = parser.parse_args().folder
    paths = sorted(folder.glob("datos_*.csv"))
    if not paths:
        parser.error("No datos_*.csv files found")
    frames = [pd.read_csv(path) for path in paths]
    size = min(map(len, frames)) // 100 * 100
    if not size:
        parser.error("Each file must contain at least 100 samples")
    destination = folder / "aligned"
    destination.mkdir(exist_ok=True)
    for path, frame in zip(paths, frames):
        frame.head(size).to_csv(destination / path.name, index=False, mode="x")

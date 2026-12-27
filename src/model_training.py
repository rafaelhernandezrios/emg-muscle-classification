"""Train and save the selected estimator with its feature order."""
from pathlib import Path
import argparse
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).resolve().parents[1]
COLUMNS = [f"{stat}_Signal{channel}" for channel in (1, 2)
           for stat in ("Media", "Standard_Deviation", "Amplitude")]
MODEL = ROOT / "models" / "emg.joblib"


def train(csv_path, output):
    data = pd.read_csv(csv_path)
    x, y = data[COLUMNS], data["Label"]
    train_x, val_x, train_y, val_y = train_test_split(
        x, y, test_size=0.25, stratify=y, random_state=42)
    candidates = [DecisionTreeClassifier(random_state=42), SVC(),
                  RandomForestClassifier(random_state=42)]
    scores = []
    for model in candidates:
        model.fit(train_x, train_y)
        scores.append(model.score(val_x, val_y))
        print(type(model).__name__, "validation", scores[-1])
    chosen = candidates[scores.index(max(scores))]
    chosen.fit(x, y)
    output.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(chosen, output)
    print("Saved", type(chosen).__name__, "to", output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=Path, default=ROOT / "data" / "features.csv")
    parser.add_argument("--output", type=Path, default=MODEL)
    args = parser.parse_args()
    train(args.csv, args.output)

# EMG muscle classification

Classify rest and contraction from two channels of electromyography (EMG). The example includes two labeled recordings, feature extraction, a comparison of three classifiers and a replay mode that works without an Arduino.

## Reproduce the example

From the repository root with Python 3.10 or later:

```bash
python -m venv .venv
source .venv/bin/activate
# Windows PowerShell instead: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python src/model_training.py
python src/real_time_classification.py --replay data/datos_rest_1687770256.csv
python src/real_time_classification.py --replay data/datos_contraccion_1687770256.csv
```

Training reads `data/features.csv`, compares a decision tree, SVM and random forest on a stratified validation split, then refits the selected model on all rows. Replay loads `models/emg.joblib` and prints ten predictions per recording. Use only model files you generated or trust.

## Data and interpretation

Each recording contains 200 rows of `data1,data2,label`. Labels are 0 for rest and 1 for contraction. The model uses the mean, population standard deviation and peak-to-peak amplitude of each channel over 20 consecutive samples. Training and replay use the same six features. Incomplete windows are discarded.

These recordings also supplied the training features. Replay checks the software path. Validation scores from adjacent windows in two recordings cannot establish performance on new sessions or participants.

## Work with new data

1. Prepare an isolated folder for the session. From that folder run the [recorder](src/data_processing/csvgenerator.py) with `--port COM3` or your serial device path. The default baud rate is 9600. Each line must contain two comma-separated integers.
2. Run [feature extraction](src/data_processing/features.py) in that folder. It reads `datos_*.csv` and writes `features.csv`. Keep a copy of any existing feature table first.
3. Run `python src/model_training.py --csv path/to/features.csv` from the repository root. Use `--output` for a separate model.
4. For live inference run `python src/real_time_classification.py --port COM3`. Use `--model` to select a different fitted file. Stop with Ctrl+C.

Keep new participant recordings and trained models out of public commits unless cleared for release.

## Related work

[Human-to-Human Knowledge Transfer using Functional Electrical Stimulation](https://ieeexplore.ieee.org/abstract/document/9283319)

## License

The original project identifies the code as MIT. Permission to reuse recordings should be checked separately.

# Dark Fleet, Round 2: submitted model code

This folder holds the code that produced the submitted file
`data_round2/submission_baseline.csv`
(sha256 985c39dd500309184fea3c68e27b38ddd8a34a518b838532c9c0f8f375f1576a).

The model is a LightGBM baseline trained on per-ship features.

## Files

- `build_features.py` builds per-ship aggregate features from the ping
  data and the side tables (117 features in total).
- `train_baseline.py` trains the model. LightGBM multiclass, learning
  rate 0.05, 63 leaves, minimum 40 rows per leaf, feature fraction 0.9,
  bagging fraction 0.9, balanced class weights, seed 42.

Validation used a time-based holdout. Ships whose tracks started before
1 August 2026 went into training (17,289 ships). Ships from 1 August
onwards formed the validation set (7,711 ships). Early stopping used a
patience of 100 rounds and stopped at round 79. The final model was
then refit on all 25,000 training ships for 79 rounds.

## Reproduce

```bash
cd <competition folder>
./venv/bin/python round2/build_features.py --split train
./venv/bin/python round2/build_features.py --split test
./venv/bin/python round2/train_baseline.py
```

This needs the `data_round2/` data files (train and test ping parquet
files, the side tables, `train_labels.csv`, `sample_submission.csv`)
and a Python environment with lightgbm 4.7.0, pandas and scikit-learn.

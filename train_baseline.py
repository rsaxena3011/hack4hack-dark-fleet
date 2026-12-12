"""Dark Fleet, Round 2: train + validate + predict.

Validation: TIME-BASED holdout mimicking a new sea. Train ships whose track
starts before 2026-08-01; validation = ships starting 2026-08-01 or later
(Arabian Sea, June-Aug; test is Bay of Bengal, Oct-Nov, same direction of
shift: later time, different conditions). NEVER a random split.

Model: LightGBM multiclass, class_weight balanced (macro-F1 over 18 classes,
rarest ~0.3%), early stopping on the time-based validation fold. Cheap
robustness to ~10% label noise: early stopping + moderate depth only.
No noise-cleaning pipeline (baseline scope).

Final model: refit on all 25,000 train ships with best_iter rounds.
Deterministic: seed 42 everywhere. Writes:
  round2/cache/oof_log.json        (val macro-F1 + per-class F1)
  data_round2/submission_baseline.csv
"""
import argparse
import json
import os

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DATA = os.path.join(ROOT, "data_round2")
CACHE = os.path.join(HERE, "cache")

SEED = 42
SPLIT_TS = 1785542400  # 2026-08-01 00:00:00 UTC (verified)

LABELS = [
    "cargo_transit", "tanker_transit", "sanctions_tanker", "at_anchor",
    "rendezvous_wait", "drifting_breakdown", "trawling", "longlining",
    "purse_seining", "research_survey", "mpa_fishing", "unlicensed_fishing",
    "fuel_transfer", "catch_transshipment", "rescue_assist", "gps_spoofing",
    "identity_swap", "going_dark",
]
LABEL2ID = {lab: i for i, lab in enumerate(LABELS)}

CAT_COLS = ["vessel_type", "flag", "dest_mode", "firmware_mode",
            "nearest_port_kind", "nearest_port_region", "sector_mode"]
DROP_COLS = ["ship_id", "track_start", "track_end"]


def load_features(split):
    return pd.read_csv(os.path.join(CACHE, f"features_{split}.csv"))


def prep(df):
    X = df.drop(columns=[c for c in DROP_COLS if c in df.columns])
    for c in CAT_COLS:
        if c in X.columns:
            X[c] = X[c].astype("category")
    return X


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(DATA, "submission_baseline.csv"))
    ap.add_argument("--skip-refit", action="store_true",
                    help="only run the validation leg (no final refit/predict)")
    args = ap.parse_args()

    train = load_features("train")
    labels = pd.read_csv(os.path.join(DATA, "train_labels.csv"))
    train = train.merge(labels, on="ship_id", how="left")
    assert train["label"].notna().all(), "train features missing labels"
    assert set(train["label"].unique()) <= set(LABELS)
    y = train["label"].map(LABEL2ID).values
    X = prep(train.drop(columns=["label"]))

    # time-based validation split (mimics a new sea)
    val_mask = train["track_start"].values >= SPLIT_TS
    tr_idx = np.where(~val_mask)[0]
    va_idx = np.where(val_mask)[0]
    print(f"train leg: {len(tr_idx):,} ships | val leg: {len(va_idx):,} ships "
          f"(val from 2026-08-01)")
    print("val class counts:", pd.Series(y[va_idx]).value_counts().sort_index().to_dict())

    params = dict(
        objective="multiclass", num_class=len(LABELS),
        learning_rate=0.05, num_leaves=63, min_data_in_leaf=40,
        feature_fraction=0.9, bagging_fraction=0.9, bagging_freq=1,
        class_weight="balanced", n_estimators=1500, random_state=SEED,
        n_jobs=4, verbose=-1,
    )
    model = lgb.LGBMClassifier(**params)
    model.fit(
        X.iloc[tr_idx], y[tr_idx],
        eval_set=[(X.iloc[va_idx], y[va_idx])],
        eval_metric="multi_logloss",
        callbacks=[lgb.early_stopping(100, verbose=False)],
    )
    best_iter = model.best_iteration_
    print(f"best_iteration: {best_iter}")

    pred_va = model.predict(X.iloc[va_idx])
    macro_f1 = f1_score(y[va_idx], pred_va, average="macro")
    per_class = f1_score(y[va_idx], pred_va, average=None, labels=list(range(len(LABELS))), zero_division=0)
    per_class_f1 = {LABELS[i]: round(float(per_class[i]), 4) for i in range(len(LABELS))}
    print(f"TIME-BASED VAL macro-F1: {macro_f1:.4f}")
    for lab, f in sorted(per_class_f1.items(), key=lambda kv: kv[1]):
        print(f"  {lab:22s} {f:.4f}  (n_val={int((y[va_idx] == LABEL2ID[lab]).sum())})")

    imp = pd.Series(model.feature_importances_, index=X.columns).sort_values(ascending=False)
    print("top 15 features:", imp.head(15).to_dict())

    log = {
        "seed": SEED,
        "split": "time-based: train track_start < 2026-08-01, val >= 2026-08-01",
        "n_train_leg": int(len(tr_idx)),
        "n_val": int(len(va_idx)),
        "params": {k: (str(v) if not isinstance(v, (int, float, str, bool)) else v)
                   for k, v in params.items()},
        "best_iteration": int(best_iter),
        "val_macro_f1": round(float(macro_f1), 4),
        "per_class_f1": per_class_f1,
        "n_features": int(X.shape[1]),
        "feature_list": list(X.columns),
        "top_features": {k: int(v) for k, v in imp.head(15).items()},
    }
    with open(os.path.join(CACHE, "oof_log.json"), "w") as f:
        json.dump(log, f, indent=2)
    print("wrote", os.path.join(CACHE, "oof_log.json"))

    if args.skip_refit:
        return

    # final refit on ALL train ships, best_iter rounds
    final = lgb.LGBMClassifier(**{**params, "n_estimators": int(best_iter)})
    final.fit(X, y)
    test = load_features("test")
    Xt = prep(test)
    # align columns to train feature order
    Xt = Xt[X.columns]
    pred = final.predict(Xt)
    sample = pd.read_csv(os.path.join(DATA, "sample_submission.csv"), dtype={"id": str})
    assert list(test["ship_id"]) == list(sample["id"]) or set(test["ship_id"]) == set(sample["id"]), \
        "test feature ids do not match sample submission ids"
    sub = pd.DataFrame({"id": sample["id"], "label": [LABELS[i] for i in pred]})
    # keep sample order exactly
    sub = sub.set_index("id").loc[sample["id"]].reset_index()
    sub.to_csv(args.out, index=False)
    print(f"wrote {args.out}: {len(sub):,} rows")
    print("pred label counts:", sub["label"].value_counts().to_dict())


if __name__ == "__main__":
    main()

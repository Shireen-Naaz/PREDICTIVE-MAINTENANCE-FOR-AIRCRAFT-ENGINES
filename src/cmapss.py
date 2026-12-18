"""Shared helpers for the C-MAPSS FD001 predictive-maintenance notebooks.

Everything that touches data loading, scaling, windowing, splitting and
evaluation lives here so that every notebook uses exactly the same,
leak-free protocol:

* the scaler is fit on training engines only and merely applied to test data;
* validation data is held out by whole engines (never by slicing windows);
* the official test set (last window of each test engine vs RUL_FD001.txt)
  is only scored once, after model choice is finished.
"""
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             mean_absolute_error, mean_squared_error,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import MinMaxScaler

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"

INDEX_COLS = ["UnitNumber", "Cycle"]
OP_COLS = [f"OpSet{i}" for i in range(1, 4)]
SENSOR_COLS = [f"SensorMeasure{i}" for i in range(1, 22)]
ALL_COLS = INDEX_COLS + OP_COLS + SENSOR_COLS

# constant (or near-constant) channels found in 01_data_wrangling.ipynb
CONSTANT_COLS = ["OpSet3", "SensorMeasure1", "SensorMeasure5", "SensorMeasure6",
                 "SensorMeasure10", "SensorMeasure14", "SensorMeasure16",
                 "SensorMeasure18", "SensorMeasure19"]

SEQ_LEN = 50          # look-back window (cycles)
FAIL_WINDOW = 50      # "fails within 50 cycles" -> positive class
WARN_WINDOW = 25      # multiclass: < 25 cycles -> class 2
RUL_CAP = 125         # piece-wise linear RUL target used for regression
SEED = 42


# --------------------------------------------------------------------- data
def load_data(drop_constant=True, data_dir=DATA_DIR):
    """Return df_train (with RUL), df_test and y_true (official test RUL).

    y_true.UnitNumber is 1-based so it lines up with df_test.UnitNumber.
    """
    data_dir = Path(data_dir)
    df_train = pd.read_csv(data_dir / "train_FD001.txt", sep=r"\s+", names=ALL_COLS)
    df_test = pd.read_csv(data_dir / "test_FD001.txt", sep=r"\s+", names=ALL_COLS)
    y_true = pd.read_csv(data_dir / "RUL_FD001.txt", sep=r"\s+", names=["RUL"])
    y_true["UnitNumber"] = y_true.index + 1

    max_cycle = df_train.groupby("UnitNumber")["Cycle"].transform("max")
    df_train["RUL"] = max_cycle - df_train["Cycle"]

    if drop_constant:
        df_train = df_train.drop(columns=CONSTANT_COLS)
        df_test = df_test.drop(columns=CONSTANT_COLS)
    return df_train, df_test, y_true


def feature_columns(df):
    return [c for c in df.columns
            if c not in INDEX_COLS + ["RUL"] and not c.startswith("failure")]


def scale(df_train, df_test, feats, feature_range=(-1, 1)):
    """Fit the scaler on TRAIN only, then apply it to both frames."""
    scaler = MinMaxScaler(feature_range=feature_range)
    df_train = df_train.copy()
    df_test = df_test.copy()
    df_train[feats] = scaler.fit_transform(df_train[feats])
    df_test[feats] = scaler.transform(df_test[feats])   # transform, NOT fit_transform
    return df_train, df_test, scaler


# ------------------------------------------------------------------- labels
def binary_label(rul, window=FAIL_WINDOW):
    return (np.asarray(rul) < window).astype(int)


def multiclass_label(rul, fail=FAIL_WINDOW, warn=WARN_WINDOW):
    rul = np.asarray(rul)
    lbl = (rul < fail).astype(int)
    lbl[rul < warn] = 2
    return lbl


# ----------------------------------------------------------------- windowing
def make_train_windows(df, feats, target, seq_len=SEQ_LEN):
    """Sliding windows per engine. Returns X, y, groups (engine id per window)."""
    xs, ys, gs = [], [], []
    for unit, g in df.groupby("UnitNumber", sort=True):
        arr = g[feats].to_numpy(dtype="float32")
        tgt = np.asarray(g[target] if isinstance(target, str) else target[g.index])
        for stop in range(seq_len, len(arr) + 1):
            xs.append(arr[stop - seq_len:stop])
            ys.append(tgt[stop - 1])
            gs.append(unit)
    return np.stack(xs), np.asarray(ys), np.asarray(gs)


def make_test_windows(df, feats, seq_len=SEQ_LEN, pad_value=0.0):
    """Last window of every test engine; short histories are front-padded."""
    xs = []
    for unit, g in df.groupby("UnitNumber", sort=True):
        arr = g[feats].to_numpy(dtype="float32")
        if len(arr) < seq_len:
            pad = np.full((seq_len - len(arr), arr.shape[1]), pad_value, dtype="float32")
            arr = np.vstack([pad, arr])
        xs.append(arr[-seq_len:])
    return np.stack(xs)


def split_by_engine(groups, val_frac=0.2, seed=SEED):
    """Boolean masks (train, val) that keep every engine entirely on one side."""
    gss = GroupShuffleSplit(n_splits=1, test_size=val_frac, random_state=seed)
    tr_idx, va_idx = next(gss.split(np.zeros(len(groups)), groups=groups))
    tr = np.zeros(len(groups), bool); tr[tr_idx] = True
    return tr, ~tr


def class_weights(y):
    """Inverse-frequency weights {class: weight} (works for 2+ classes)."""
    classes, counts = np.unique(y, return_counts=True)
    total = counts.sum()
    return {int(c): float(total / (len(classes) * n)) for c, n in zip(classes, counts)}


# --------------------------------------------------------------- evaluation
def bootstrap_ci(metric_fn, y_true, y_pred, n=2000, seed=SEED, alpha=0.05):
    rng = np.random.default_rng(seed)
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    vals = []
    for _ in range(n):
        idx = rng.integers(0, len(y_true), len(y_true))
        vals.append(metric_fn(y_true[idx], y_pred[idx]))
    lo, hi = np.percentile(vals, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(lo), float(hi)


def classification_metrics(y_true, y_pred, y_prob=None, multiclass=False):
    avg = "macro" if multiclass else "binary"
    out = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, average=avg, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, average=avg, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, average=avg, zero_division=0)),
        "n_test": int(len(y_true)),
        "positive_rate_test": float(np.mean(np.asarray(y_true) > 0)),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
    }
    if y_prob is not None and not multiclass:
        out["roc_auc"] = float(roc_auc_score(y_true, y_prob))
    lo, hi = bootstrap_ci(lambda a, b: f1_score(a, b, average=avg, zero_division=0), y_true, y_pred)
    out["f1_ci95"] = [lo, hi]
    return out


def regression_metrics(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    lo, hi = bootstrap_ci(lambda a, b: np.sqrt(mean_squared_error(a, b)), y_true, y_pred)
    return {"rmse": rmse, "mae": float(mean_absolute_error(y_true, y_pred)),
            "mse": rmse ** 2, "rmse_ci95": [lo, hi], "n_test": int(len(y_true))}


def nasa_score(y_true, y_pred):
    """Asymmetric PHM08 scoring function (late predictions are penalised more)."""
    d = np.asarray(y_pred, float) - np.asarray(y_true, float)
    return float(np.sum(np.where(d < 0, np.exp(-d / 13) - 1, np.exp(d / 10) - 1)))


def save_result(name, metrics, results_dir=RESULTS_DIR):
    Path(results_dir).mkdir(exist_ok=True)
    with open(Path(results_dir) / f"{name}.json", "w") as f:
        json.dump(metrics, f, indent=2)
    return metrics


def set_seeds(seed=SEED):
    import random
    random.seed(seed); np.random.seed(seed)
    try:
        import tensorflow as tf
        tf.random.set_seed(seed)
    except ImportError:
        pass

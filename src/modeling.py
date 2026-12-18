"""Helpers for the modelling notebook: splits, pipelines, metrics, lift/gain."""
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# Chronological split (never shuffle time-ordered data: the model must only
# ever learn from games played BEFORE the games it is asked to predict).
TRAIN_LAST_SEASON = 22013   # 2000-01 .. 2013-14   -> fit models
VALID_LAST_SEASON = 22016   # 2014-15 .. 2016-17   -> choose hyper-parameters
                            # 2017-18 .. 2022-23   -> final, untouched test set


def time_split(df):
    train = df[df["season_id"] <= TRAIN_LAST_SEASON]
    valid = df[(df["season_id"] > TRAIN_LAST_SEASON) & (df["season_id"] <= VALID_LAST_SEASON)]
    test = df[df["season_id"] > VALID_LAST_SEASON]
    return train, valid, test


def season_label(season_id):
    start = int(season_id) - 20000
    return f"{start}-{str(start + 1)[-2:]}"


def make_pipeline(model, scale=True):
    steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale:
        steps.append(("scaler", StandardScaler()))
    steps.append(("model", model))
    return Pipeline(steps)


def gain_lift_at_fraction(y_true, probability, fraction=0.20):
    """Share of all home wins captured in the top `fraction` of games ranked by
    predicted home-win probability, and the lift over random selection."""
    res = pd.DataFrame({"actual": np.asarray(y_true, dtype=int), "p": np.asarray(probability)})
    res = res.sort_values("p", ascending=False)
    n = max(1, int(np.ceil(fraction * len(res))))
    top = res.iloc[:n]
    gain = top["actual"].sum() / res["actual"].sum()
    return gain, gain / (n / len(res))


def cumulative_gain_curve(y_true, probability):
    res = pd.DataFrame({"actual": np.asarray(y_true, dtype=int), "p": np.asarray(probability)})
    res = res.sort_values("p", ascending=False).reset_index(drop=True)
    x = np.arange(1, len(res) + 1) / len(res)
    y = res["actual"].cumsum() / res["actual"].sum()
    return np.r_[0, x], np.r_[0, y]


def score(y_true, probability, threshold=0.5):
    gain, lift = gain_lift_at_fraction(y_true, probability, 0.20)
    return {
        "accuracy": accuracy_score(y_true, probability >= threshold),
        "roc_auc": roc_auc_score(y_true, probability),
        "log_loss": log_loss(y_true, probability),
        "brier": brier_score_loss(y_true, probability),
        "gain_at_20": gain,
        "lift_at_20": lift,
    }


def paired_bootstrap_diff(y_true, p_a, p_b, metric="accuracy", n_boot=2000, seed=42):
    """95% interval for metric(A) - metric(B) on the same games."""
    rng = np.random.default_rng(seed)
    y, a, b = np.asarray(y_true), np.asarray(p_a), np.asarray(p_b)
    diffs = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        if metric == "accuracy":
            diffs.append(((a[idx] >= .5) == y[idx]).mean() - ((b[idx] >= .5) == y[idx]).mean())
        else:
            diffs.append(roc_auc_score(y[idx], a[idx]) - roc_auc_score(y[idx], b[idx]))
    return np.percentile(diffs, [2.5, 97.5])

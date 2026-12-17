"""Classification metrics and statistical uncertainty."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src import config


def classification_metrics(y: np.ndarray, pred: np.ndarray, score: np.ndarray,
                           probabilistic: bool) -> dict:
    y, pred, score = np.asarray(y), np.asarray(pred), np.asarray(score)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    out = {
        "n": int(len(y)),
        "base_rate": float(y.mean()),
        "pred_up_share": float(pred.mean()),
        "accuracy": accuracy_score(y, pred),
        "balanced_accuracy": balanced_accuracy_score(y, pred),
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred, zero_division=0),
        "f1": f1_score(y, pred, zero_division=0),
        "roc_auc": roc_auc_score(y, score) if len(np.unique(y)) == 2 else np.nan,
        "log_loss": log_loss(y, np.clip(score, 1e-6, 1 - 1e-6), labels=[0, 1]) if probabilistic else np.nan,
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }
    out["binomial_p_vs_base_rate"] = binomial_test_vs_base_rate(y, pred)
    return out


def binomial_test_vs_base_rate(y: np.ndarray, pred: np.ndarray) -> float:
    """One-sided test: is accuracy above the always-up accuracy (the base rate)?"""
    correct = int((np.asarray(y) == np.asarray(pred)).sum())
    return float(stats.binomtest(correct, len(y), p=float(np.mean(y)), alternative="greater").pvalue)


def stationary_bootstrap_indices(n: int, mean_block: float, rng: np.random.Generator) -> np.ndarray:
    """One resample of positions 0..n-1 (Politis & Romano, 1994), wrapping around."""
    p = 1.0 / mean_block
    idx = np.empty(n, dtype=int)
    idx[0] = rng.integers(n)
    new_block = rng.random(n) < p
    starts = rng.integers(n, size=n)
    for i in range(1, n):
        idx[i] = starts[i] if new_block[i] else (idx[i - 1] + 1) % n
    return idx


def bootstrap_ci(stat_fn, arrays: list[np.ndarray], reps: int = config.BOOTSTRAP_REPS,
                 mean_block: float = config.BOOTSTRAP_BLOCK, alpha: float = 0.05,
                 seed: int = config.SEED) -> tuple[float, float]:
    """Percentile CI of stat_fn(*arrays) under the stationary block bootstrap."""
    rng = np.random.default_rng(seed)
    n = len(arrays[0])
    vals = []
    for _ in range(reps):
        idx = stationary_bootstrap_indices(n, mean_block, rng)
        try:
            vals.append(stat_fn(*[a[idx] for a in arrays]))
        except ValueError:  # e.g. a resample with a single class for AUC
            continue
    lo, hi = np.nanpercentile(vals, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(lo), float(hi)


def sharpe_se_lo(returns: np.ndarray, periods: int = config.TRADING_DAYS) -> float:
    """Annualized standard error of the Sharpe ratio under i.i.d. returns (Lo, 2002)."""
    r = np.asarray(returns)
    sd = r.std(ddof=1)
    if sd == 0:
        return np.nan
    sr = r.mean() / sd
    return float(np.sqrt((1 + 0.5 * sr ** 2) / len(r)) * np.sqrt(periods))


def permutation_importance_auc(model, X_val: np.ndarray, y_val: np.ndarray, feature_names,
                               seed: int = config.SEED) -> pd.Series:
    """Mean drop in ROC-AUC when each feature is shuffled in the validation rows."""
    res = permutation_importance(model, X_val, y_val, scoring="roc_auc",
                                 n_repeats=config.PERMUTATION_REPEATS, random_state=seed, n_jobs=1)
    return pd.Series(res.importances_mean, index=feature_names)

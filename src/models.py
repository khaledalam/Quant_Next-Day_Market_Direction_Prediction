"""Model pipelines, non-learned references and walk-forward tuning."""

from __future__ import annotations

import itertools
import math

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier

from src import config
from src.features import FEATURE_NAMES
from src.splits import Split

PROBABILISTIC = {"logistic_regression", "random_forest", "xgboost"}


def build_model(name: str, params: dict) -> Pipeline:
    """Return an unfitted pipeline. Scaling lives inside the pipeline, so it is fitted
    only on whatever training rows the pipeline is fitted on."""
    if name == "logistic_regression":
        est = LogisticRegression(C=params["C"], max_iter=1000)
        return Pipeline([("scaler", StandardScaler()), ("model", est)])
    if name == "svm":
        # No probability calibration: SVC(probability=True) runs a shuffled internal CV,
        # which breaks time ordering. Scores come from decision_function instead.
        est = SVC(kernel="rbf", C=params["C"], gamma=params["gamma"])
        return Pipeline([("scaler", StandardScaler()), ("model", est)])
    if name == "random_forest":
        est = RandomForestClassifier(
            n_estimators=500,
            max_depth=params["max_depth"],
            min_samples_leaf=params["min_samples_leaf"],
            max_features=params["max_features"],
            n_jobs=-1,
            random_state=config.SEED,
        )
        return Pipeline([("model", est)])
    if name == "xgboost":
        est = XGBClassifier(
            n_estimators=params["n_estimators"],
            learning_rate=params["learning_rate"],
            max_depth=params["max_depth"],
            reg_lambda=params["reg_lambda"],
            subsample=0.8,
            colsample_bytree=0.8,
            objective="binary:logistic",
            eval_metric="logloss",
            tree_method="hist",
            n_jobs=-1,
            random_state=config.SEED,
        )
        return Pipeline([("model", est)])
    raise ValueError(f"Unknown model: {name}")


def score(model: Pipeline, name: str, X) -> np.ndarray:
    """Probability of class 1, or SVM decision-function value."""
    if name in PROBABILISTIC:
        return model.predict_proba(X)[:, 1]
    return model.decision_function(X)


def classify(scores: np.ndarray, name: str) -> np.ndarray:
    """Fixed thresholds: p >= 0.5, or f(x) > 0 for the SVM."""
    if name in PROBABILISTIC:
        return (scores >= 0.5).astype(int)
    return (scores > 0).astype(int)


def param_configs(name: str) -> list[dict]:
    grid = config.PARAM_GRIDS[name]
    keys = list(grid)
    return [dict(zip(keys, values)) for values in itertools.product(*grid.values())]


def complexity_key(name: str, params: dict) -> tuple:
    """Sort key: smaller = more regularized. Used only to break near-ties in AUC."""
    n_feat = len(FEATURE_NAMES)
    if name == "logistic_regression":
        return (params["C"],)
    if name == "svm":
        gamma = 1.0 / n_feat if params["gamma"] == "scale" else params["gamma"]  # features are standardized
        return (params["C"], gamma)
    if name == "random_forest":
        mf = math.sqrt(n_feat) / n_feat if params["max_features"] == "sqrt" else params["max_features"]
        return (params["max_depth"], -params["min_samples_leaf"], mf)
    if name == "xgboost":
        return (params["max_depth"], params["n_estimators"] * params["learning_rate"], -params["reg_lambda"])
    raise ValueError(name)


def predict_splits(name: str, params: dict, df: pd.DataFrame, splits: list[Split]) -> pd.DataFrame:
    """Fit a fresh model on each split's training rows and predict its evaluation rows."""
    X = df[FEATURE_NAMES].to_numpy()
    y = df["target"].to_numpy()
    parts = []
    for sp in splits:
        model = build_model(name, params)
        model.fit(X[sp.train], y[sp.train])
        s = score(model, name, X[sp.test])
        parts.append(pd.DataFrame(
            {"score": s, "pred": classify(s, name), "target": y[sp.test], "split": sp.name},
            index=df.index[sp.test],
        ))
    return pd.concat(parts)


def predict_reference(name: str, df: pd.DataFrame, splits: list[Split]) -> pd.DataFrame:
    """Non-learned references: always up, persistence, random."""
    y = df["target"].to_numpy()
    parts = []
    for i, sp in enumerate(splits):
        n = len(sp.test)
        if name == "always_up":
            s = np.ones(n)
            pred = np.ones(n, dtype=int)
        elif name == "persistence":
            s = df["ret_0"].to_numpy()[sp.test]
            pred = (s > 0).astype(int)
        elif name == "random":
            rng = np.random.default_rng(config.SEED + i)
            base = y[sp.train].mean()
            s = rng.uniform(size=n)
            pred = (s < base).astype(int)
        else:
            raise ValueError(name)
        parts.append(pd.DataFrame(
            {"score": s, "pred": pred, "target": y[sp.test], "split": sp.name},
            index=df.index[sp.test],
        ))
    return pd.concat(parts)


def tune(name: str, df: pd.DataFrame, folds: list[Split]) -> tuple[dict, pd.DataFrame]:
    """Grid search by mean validation ROC-AUC over the walk-forward folds.

    Configurations within AUC_TIE_TOLERANCE of the best are treated as ties and
    the most regularized one is chosen. Returns (best_params, full trial log).
    """
    rows = []
    for params in param_configs(name):
        preds = predict_splits(name, params, df, folds)
        aucs = {f"auc_{fname}": roc_auc_score(g["target"], g["score"]) for fname, g in preds.groupby("split")}
        vals = list(aucs.values())
        rows.append({"model": name, "params": params, "mean_auc": float(np.mean(vals)),
                     "std_auc": float(np.std(vals, ddof=1)), **aucs})
    log = pd.DataFrame(rows)
    best_auc = log["mean_auc"].max()
    near = log[log["mean_auc"] >= best_auc - config.AUC_TIE_TOLERANCE]
    chosen = min(near["params"], key=lambda p: complexity_key(name, p))
    log["selected"] = log["params"].apply(lambda p: p == chosen)
    return chosen, log

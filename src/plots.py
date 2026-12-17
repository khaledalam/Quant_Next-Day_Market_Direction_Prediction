"""Figures. Each function draws one figure and saves it to results/figures."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402
from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve  # noqa: E402

from src import config  # noqa: E402

sns.set_theme(style="whitegrid", context="notebook")

LABELS = {
    "logistic_regression": "Logistic Regression",
    "svm": "SVM (RBF)",
    "random_forest": "Random Forest",
    "xgboost": "XGBoost",
    "always_up": "Always up / Buy-and-hold",
    "persistence": "Persistence",
    "random": "Random",
    "buy_and_hold": "Buy-and-hold",
}
COLORS = dict(zip(config.MODEL_NAMES, sns.color_palette("deep", 4)))
COLORS["buy_and_hold"] = "black"


def _save(fig, name):
    config.FIGURES.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(config.FIGURES / name, dpi=130)
    plt.close(fig)


def plot_roc(preds: dict[str, pd.DataFrame], title: str, filename: str):
    fig, ax = plt.subplots(figsize=(6, 5.5))
    for name, p in preds.items():
        fpr, tpr, _ = roc_curve(p["target"], p["score"])
        auc = roc_auc_score(p["target"], p["score"])
        ax.plot(fpr, tpr, label=f"{LABELS[name]} (AUC {auc:.3f})", color=COLORS.get(name))
    ax.plot([0, 1], [0, 1], ls="--", color="grey", lw=1)
    ax.set(xlabel="False positive rate", ylabel="True positive rate", title=title)
    ax.legend(loc="lower right", fontsize=9)
    _save(fig, filename)


def plot_confusion(preds: dict[str, pd.DataFrame], title: str, filename: str):
    fig, axes = plt.subplots(1, len(preds), figsize=(3.6 * len(preds), 3.4))
    for ax, (name, p) in zip(np.atleast_1d(axes), preds.items()):
        cm = confusion_matrix(p["target"], p["pred"], labels=[0, 1])
        sns.heatmap(cm, annot=True, fmt="d", cbar=False, cmap="Blues", ax=ax,
                    xticklabels=["down", "up"], yticklabels=["down", "up"])
        ax.set(title=LABELS[name], xlabel="Predicted", ylabel="Actual")
    fig.suptitle(title)
    _save(fig, filename)


def plot_equity(curves: dict[str, pd.Series], title: str, filename: str):
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 7), sharex=True,
                                   gridspec_kw={"height_ratios": [2, 1]})
    for name, w in curves.items():
        lw = 2 if name == "buy_and_hold" else 1.3
        ax1.plot(w.index, w.values, label=LABELS[name], color=COLORS.get(name), lw=lw)
        dd = w / np.maximum.accumulate(np.maximum(w.values, 1.0)) - 1.0
        ax2.plot(w.index, dd.values, color=COLORS.get(name), lw=lw)
    ax1.set(ylabel="Wealth (start = 1)", title=title)
    ax1.legend(fontsize=9)
    ax2.set(ylabel="Drawdown")
    _save(fig, filename)


def plot_rolling_accuracy(preds: dict[str, pd.DataFrame], window: int, filename: str):
    fig, ax = plt.subplots(figsize=(9, 4))
    for name, p in preds.items():
        acc = (p["pred"] == p["target"]).rolling(window).mean()
        ax.plot(acc.index, acc.values, label=LABELS[name], color=COLORS.get(name), lw=1.2)
    any_p = next(iter(preds.values()))
    base = any_p["target"].rolling(window).mean()
    ax.plot(base.index, base.values, color="black", ls="--", lw=1.2, label="Base rate (always up)")
    ax.axhline(0.5, color="grey", lw=0.8)
    ax.set(ylabel=f"{window}-day rolling accuracy", title="Rolling accuracy, test period")
    ax.legend(fontsize=8, ncol=3)
    _save(fig, filename)


def plot_feature_importance(imp: pd.DataFrame, filename: str):
    """imp: rows = features, columns = models, values = mean AUC drop."""
    order = imp.mean(axis=1).sort_values().index
    fig, ax = plt.subplots(figsize=(8, 7))
    imp.loc[order].rename(columns=LABELS).plot.barh(ax=ax, width=0.8,
                                                    color=[COLORS[c] for c in imp.columns])
    ax.axvline(0, color="black", lw=0.8)
    ax.set(xlabel="Mean drop in ROC-AUC when permuted (validation folds)",
           title="Permutation importance")
    ax.legend(fontsize=9, loc="lower right")
    _save(fig, filename)


def plot_cost_sensitivity(table: pd.DataFrame, filename: str):
    """table: index = cost in bps, columns = strategies, values = annualized return."""
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for name in table.columns:
        lw = 2 if name == "buy_and_hold" else 1.3
        ax.plot(table.index, table[name].values * 100, marker="o", label=LABELS[name],
                color=COLORS.get(name), lw=lw)
    ax.set(xlabel="One-way transaction cost (bps)", ylabel="Annualized return (%)",
           title="Cost sensitivity, test period (next-open execution)")
    ax.legend(fontsize=9)
    _save(fig, filename)

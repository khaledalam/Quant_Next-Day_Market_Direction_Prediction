"""Chronological splits, walk-forward folds and purging.

Purge rule used everywhere: a row may be used to train a model that is
evaluated from date `eval_start` onward only if its label was realized
strictly before `eval_start`, i.e. label_date < eval_start. With a one-day
horizon this drops exactly the row t = a - 1 at each boundary.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src import config
from src.features import FEATURE_NAMES


@dataclass(frozen=True)
class Split:
    name: str
    train: np.ndarray  # integer positions into the dataset
    test: np.ndarray


def build_dataset(features: pd.DataFrame, labels: pd.DataFrame,
                  start: str = config.SAMPLE_START, end: str = config.SAMPLE_END) -> pd.DataFrame:
    """Join features and labels on the modelling sample; drop warm-up rows."""
    df = features.join(labels, how="inner").loc[start:end]
    return df.dropna(subset=FEATURE_NAMES)


def purged_train_positions(df: pd.DataFrame, eval_start: pd.Timestamp) -> np.ndarray:
    mask = (df["label_date"] < eval_start).to_numpy()
    return np.flatnonzero(mask)


def walk_forward_folds(df: pd.DataFrame, windows=config.VALIDATION_WINDOWS) -> list[Split]:
    """Expanding-window folds over the half-year validation windows."""
    folds = []
    for k, (start, end) in enumerate(windows, start=1):
        in_window = (df.index >= pd.Timestamp(start)) & (df.index <= pd.Timestamp(end))
        test_pos = np.flatnonzero(in_window)
        if len(test_pos) == 0:
            continue
        eval_start = df.index[test_pos[0]]
        folds.append(Split(f"fold_{k}", purged_train_positions(df, eval_start), test_pos))
    return folds


def test_blocks(df: pd.DataFrame, test_start: str = config.TEST_START,
                block: int = config.TEST_REFIT_BLOCK) -> list[Split]:
    """Quarterly refit blocks over the test period, each trained on all realized labels."""
    test_pos = np.flatnonzero(df.index >= pd.Timestamp(test_start))
    blocks = []
    for i in range(0, len(test_pos), block):
        pos = test_pos[i:i + block]
        eval_start = df.index[pos[0]]
        blocks.append(Split(f"block_{i // block + 1}", purged_train_positions(df, eval_start), pos))
    return blocks

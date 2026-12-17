import numpy as np
import pandas as pd
import pytest

from src import config
from src.features import compute_features
from src.splits import build_dataset, test_blocks as make_test_blocks, walk_forward_folds
from src.target import make_target


@pytest.fixture
def dataset(long_ohlcv):
    return build_dataset(compute_features(long_ohlcv), make_target(long_ohlcv["Close"]))


def test_dataset_sample_bounds(dataset):
    assert dataset.index[0] >= pd.Timestamp(config.SAMPLE_START)
    assert dataset.index[-1] <= pd.Timestamp(config.SAMPLE_END)
    assert not dataset.isna().any().any()


def test_folds_chronological_purged_and_before_test(dataset):
    folds = walk_forward_folds(dataset)
    assert len(folds) == 8
    test_start = pd.Timestamp(config.TEST_START)
    prev_val_end = None
    for sp in folds:
        tr, va = dataset.index[sp.train], dataset.index[sp.test]
        assert tr.max() < va.min()
        assert va.max() < test_start
        assert tr.min() == dataset.index[0]  # expanding window
        # purge: training labels all realized before the first validation day
        assert dataset["label_date"].iloc[sp.train].max() < va.min()
        # exactly one row (t = a-1) removed at the boundary
        a = sp.test[0]
        assert sp.train[-1] == a - 2
        if prev_val_end is not None:
            assert va.min() > prev_val_end
        prev_val_end = va.max()
        assert len(np.intersect1d(sp.train, sp.test)) == 0


def test_test_blocks(dataset):
    blocks = make_test_blocks(dataset)
    test_pos = np.flatnonzero(dataset.index >= pd.Timestamp(config.TEST_START))
    covered = np.concatenate([b.test for b in blocks])
    np.testing.assert_array_equal(covered, test_pos)
    assert all(len(b.test) == config.TEST_REFIT_BLOCK for b in blocks[:-1])
    for b in blocks:
        assert b.train[-1] == b.test[0] - 2
        assert dataset["label_date"].iloc[b.train].max() < dataset.index[b.test[0]]


def test_no_shuffling_anywhere():
    import inspect

    import src.models as m
    import src.splits as s
    for mod in (m, s):
        code = inspect.getsource(mod)
        assert "shuffle=True" not in code
        assert "KFold" not in code
        assert "train_test_split" not in code

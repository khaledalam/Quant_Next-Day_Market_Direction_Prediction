import numpy as np
import pandas as pd

from src.data import clean_ohlcv, validate_ohlcv


def test_validation_flags_injected_errors(ohlcv):
    bad = ohlcv.copy()
    bad.iloc[10, bad.columns.get_loc("Close")] = np.nan
    bad.iloc[20, bad.columns.get_loc("Low")] = bad.iloc[20]["High"] * 1.1   # low above open/close
    bad.iloc[30, bad.columns.get_loc("Volume")] = 0
    bad.iloc[40, bad.columns.get_loc("Open")] = -1.0
    rep = validate_ohlcv(bad)
    assert rep["rows_missing_price"] == 1
    assert rep["rows_ohlc_inconsistent"] >= 1
    assert rep["volume_missing_or_zero"] == 1
    assert rep["rows_nonpositive_price"] == 1


def test_cleaning_drops_bad_prices_and_never_backfills(ohlcv):
    bad = ohlcv.copy()
    bad.iloc[10, bad.columns.get_loc("Close")] = np.nan
    bad.iloc[0, bad.columns.get_loc("Volume")] = 0          # first value: nothing to fill from
    bad.iloc[50, bad.columns.get_loc("Volume")] = np.nan    # single gap: filled from day 49
    bad.iloc[[100, 101], bad.columns.get_loc("Volume")] = 0  # two-day gap: only the first is filled
    out, log = clean_ohlcv(bad)

    assert len(out) == len(ohlcv) - 1
    assert log["rows_dropped_bad_price"] == 1
    assert np.isnan(out["Volume"].iloc[0])                  # not backfilled
    assert out.loc[ohlcv.index[50], "Volume"] == ohlcv["Volume"].iloc[49]
    assert out.loc[ohlcv.index[100], "Volume"] == ohlcv["Volume"].iloc[99]
    assert np.isnan(out.loc[ohlcv.index[101], "Volume"])
    assert log["volume_values_forward_filled"] == 2


def test_cleaning_sorts_and_dedupes(ohlcv):
    shuffled = ohlcv.iloc[::-1]
    dup = pd.concat([shuffled, shuffled.iloc[[0]]])
    out, _ = clean_ohlcv(dup)
    assert len(out) == len(ohlcv)
    assert out.index.is_monotonic_increasing and not out.index.has_duplicates

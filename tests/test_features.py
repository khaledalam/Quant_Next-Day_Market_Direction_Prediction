import inspect

import numpy as np
import pandas as pd
import pytest

from src import features as F
from src.features import FEATURE_NAMES, compute_features


def test_eighteen_features(ohlcv):
    out = compute_features(ohlcv)
    assert list(out.columns) == FEATURE_NAMES
    assert len(FEATURE_NAMES) == 18


@pytest.mark.parametrize("tau_pos", [60, 150, 251, 399])
def test_truncation_invariance(ohlcv, tau_pos):
    """Features up to tau must not change when data after tau are removed."""
    full = compute_features(ohlcv)
    trunc = compute_features(ohlcv.iloc[: tau_pos + 1])
    pd.testing.assert_frame_equal(full.iloc[: tau_pos + 1], trunc, check_exact=False, rtol=1e-12, atol=1e-12)


def test_future_shock_does_not_leak(ohlcv):
    """Changing prices after tau leaves every feature at <= tau untouched."""
    tau = 200
    shocked = ohlcv.copy()
    shocked.iloc[tau + 1:, :4] *= 1.5
    shocked.iloc[tau + 1:, 4] *= 3.0
    a = compute_features(ohlcv).iloc[: tau + 1]
    b = compute_features(shocked).iloc[: tau + 1]
    pd.testing.assert_frame_equal(a, b)


def test_target_not_used(ohlcv):
    with_target = ohlcv.assign(target=np.random.default_rng(0).integers(0, 2, len(ohlcv)))
    pd.testing.assert_frame_equal(compute_features(ohlcv), compute_features(with_target))
    assert "target" not in compute_features(with_target).columns


def test_no_forbidden_operations_in_feature_code():
    src = inspect.getsource(F)
    code_lines = [line.split("#")[0] for line in src.splitlines()]
    code = "\n".join(code_lines)
    assert "shift(-" not in code
    assert "center=True" not in code
    assert "bfill" not in code and "backfill" not in code


def test_rsi_matches_manual_wilder():
    rng = np.random.default_rng(3)
    close = pd.Series(100 + np.cumsum(rng.normal(0, 1, 80)))
    n = 14
    delta = close.diff().to_numpy()
    up, down = np.clip(delta, 0, None), np.clip(-delta, 0, None)
    # ewm(alpha, adjust=False) seeds with the first available value (index 1)
    au, ad = up[1], down[1]
    manual = [np.nan, np.nan]
    for t in range(2, len(close)):
        au = au + (up[t] - au) / n
        ad = ad + (down[t] - ad) / n
        manual.append(100 - 100 / (1 + au / ad))
    got = F.rsi(close, n)
    np.testing.assert_allclose(got.iloc[n + 1:].to_numpy(), np.array(manual)[n + 1:], rtol=1e-10)


def test_rsi_all_gains_is_100():
    close = pd.Series(np.arange(1.0, 50.0))
    assert F.rsi(close).dropna().eq(100.0).all()


def test_realized_vol_matches_numpy():
    rng = np.random.default_rng(5)
    close = pd.Series(100 * np.exp(np.cumsum(rng.normal(0, 0.01, 60))))
    got = F.realized_vol(close, 20).iloc[-1]
    lr = np.log(close / close.shift(1)).iloc[-20:].to_numpy()
    assert got == pytest.approx(np.std(lr, ddof=1) * np.sqrt(252))


def test_macd_normalized_by_close(ohlcv):
    out = compute_features(ohlcv)
    m = F.macd(ohlcv["Close"])
    np.testing.assert_allclose(out["macd_hist"], m["hist"] / ohlcv["Close"])

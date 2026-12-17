import numpy as np
import pandas as pd
import pytest

from src import backtest as bt
from src.target import make_target


@pytest.fixture
def prices():
    idx = pd.bdate_range("2021-01-04", periods=5)
    return pd.DataFrame({"Open": [100.0, 101.0, 103.0, 102.0, 104.0],
                         "Close": [100.5, 102.0, 102.5, 103.0, 105.0]}, index=idx)


def test_next_open_hand_computed(prices):
    c = 0.001
    pos = pd.Series([1.0, 1.0, 0.0], index=prices.index[:3])
    res = bt.run_backtest(pos, prices, c, "next_open")
    expected = [
        1 * (103 / 101 - 1) - c * 1,   # enter at O_1
        1 * (102 / 103 - 1) - c * 0,   # hold
        0 * (104 / 102 - 1) - c * 1,   # exit at O_3
    ]
    np.testing.assert_allclose(res["net"].to_numpy(), expected)


def test_same_close_hand_computed(prices):
    c = 0.0005
    pos = pd.Series([0.0, 1.0, 1.0, 0.0], index=prices.index[:4])
    res = bt.run_backtest(pos, prices, c, "same_close")
    expected = [0.0, 102.5 / 102 - 1 - c, 103 / 102.5 - 1, -c]
    np.testing.assert_allclose(res["net"].to_numpy(), expected)


def test_unrealized_decisions_dropped(prices):
    pos = pd.Series(1.0, index=prices.index)
    assert len(bt.run_backtest(pos, prices, 0.0, "next_open")) == 3   # needs O_{t+2}
    assert len(bt.run_backtest(pos, prices, 0.0, "same_close")) == 4  # needs C_{t+1}


def test_buy_and_hold_pays_one_entry_cost(ohlcv):
    c = 0.0005
    idx = ohlcv.index[:-1]
    res = bt.run_backtest(bt.buy_and_hold_positions(idx), ohlcv, c, "same_close")
    assert res["cost"].sum() == pytest.approx(c)
    close = ohlcv["Close"]
    gross_growth = close.iloc[-1] / close.iloc[0]
    first_r = close.iloc[1] / close.iloc[0] - 1
    expected = gross_growth * (1 + first_r - c) / (1 + first_r)
    assert res["wealth"].iloc[-1] == pytest.approx(expected)


def test_alignment_perfect_foresight_vs_lagged(ohlcv):
    """s_t = y_t must look (implausibly) perfect; the same signal one day late must not."""
    y = make_target(ohlcv["Close"])["target"].astype(float)
    perfect = bt.performance_summary(bt.run_backtest(y, ohlcv, 0.0, "same_close"))
    lagged = bt.performance_summary(bt.run_backtest(y.shift(1).fillna(0), ohlcv, 0.0, "same_close"))
    res = bt.run_backtest(y, ohlcv, 0.0, "same_close")
    assert (res.loc[res["position"] == 1, "gross"] > 0).all()
    assert perfect["sharpe"] > 10
    assert lagged["sharpe"] < 3


def test_max_drawdown():
    w = pd.Series([1.1, 1.21, 0.605, 0.9])
    assert bt.max_drawdown(w) == pytest.approx(0.5)


def test_break_even_cost():
    idx = pd.bdate_range("2021-01-04", periods=5)
    closes = [100.0, 102.0, 99.0, 103.0, 104.0]  # one falling day
    prices = pd.DataFrame({"Open": closes, "Close": closes}, index=idx)
    # Always in cash while the index rises overall: behind buy-and-hold even at zero cost.
    cash = pd.Series(0.0, index=prices.index[:4])
    assert bt.break_even_cost(cash, prices, "same_close") == 0.0
    # Avoiding the only falling day beats buy-and-hold at zero cost, so break-even is positive.
    c = prices["Close"]
    timing = (c.shift(-1) > c).astype(float).iloc[:4]
    be = bt.break_even_cost(timing, prices, "same_close")
    assert be > 0
    s = bt.performance_summary(bt.run_backtest(timing, prices, be, "same_close"))["annualized_return"]
    b = bt.performance_summary(bt.run_backtest(bt.buy_and_hold_positions(timing.index), prices, be,
                                               "same_close"))["annualized_return"]
    assert s == pytest.approx(b, abs=1e-3)

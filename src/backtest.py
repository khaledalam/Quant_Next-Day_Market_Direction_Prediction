"""Long/cash backtest and investment metrics.

A decision s_t is made at the close of day t. It is multiplied only by a
return realized after t:
  next_open  (primary):   O_{t+2} / O_{t+1} - 1, trade executed at O_{t+1}
  same_close (idealized): C_{t+1} / C_t - 1,     trade executed at C_t
Cost: c * |s_t - s_{t-1}| with s_{-1} = 0 (the strategy starts in cash).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src import config

EXECUTIONS = ("next_open", "same_close")


def forward_returns(prices: pd.DataFrame, execution: str) -> pd.Series:
    """Return earned by a decision taken at the close of each date (NaN if not yet realized)."""
    if execution == "next_open":
        o = prices["Open"]
        return o.shift(-2) / o.shift(-1) - 1.0
    if execution == "same_close":
        c = prices["Close"]
        return c.shift(-1) / c - 1.0
    raise ValueError(f"Unknown execution: {execution}")


def run_backtest(positions: pd.Series, prices: pd.DataFrame, cost: float,
                 execution: str = "next_open") -> pd.DataFrame:
    """Daily backtest, one row per decision date. Decisions whose return is not
    realized within the price data (the last one under next_open) are dropped."""
    fwd = forward_returns(prices, execution).reindex(positions.index)
    bt = pd.DataFrame({"position": positions.astype(float), "gross": fwd}).dropna()
    prev = bt["position"].shift(1).fillna(0.0)
    bt["turnover"] = (bt["position"] - prev).abs()
    bt["cost"] = cost * bt["turnover"]
    bt["net"] = bt["position"] * bt["gross"] - bt["cost"]
    bt["wealth"] = (1.0 + bt["net"]).cumprod()
    return bt


def max_drawdown(wealth: pd.Series) -> float:
    w = np.concatenate([[1.0], np.asarray(wealth)])
    peak = np.maximum.accumulate(w)
    return float(np.max(1.0 - w / peak))


def performance_summary(bt: pd.DataFrame, periods: int = config.TRADING_DAYS) -> dict:
    r = bt["net"].to_numpy()
    n = len(r)
    wealth_end = float(np.prod(1.0 + r))
    sd = r.std(ddof=1)
    return {
        "days": n,
        "cumulative_return": wealth_end - 1.0,
        "annualized_return": wealth_end ** (periods / n) - 1.0,
        "annualized_volatility": sd * np.sqrt(periods),
        "sharpe": r.mean() / sd * np.sqrt(periods) if sd > 0 else np.nan,
        "max_drawdown": max_drawdown(bt["wealth"]),
        "exposure": float(bt["position"].mean()),
        "trades": int(bt["turnover"].sum()),
        "total_cost": float(bt["cost"].sum()),
    }


def buy_and_hold_positions(index: pd.Index) -> pd.Series:
    return pd.Series(1.0, index=index)


def break_even_cost(positions: pd.Series, prices: pd.DataFrame, execution: str = "next_open",
                    hi: float = 0.02, tol: float = 1e-6) -> float:
    """One-way cost c at which the strategy's annualized return equals buy-and-hold's.

    Returns 0.0 if the strategy is already behind at zero cost, and NaN if it is
    still ahead at `hi` (i.e. break-even above 200 bps).
    """
    bh = buy_and_hold_positions(positions.index)

    def gap(c):
        s = performance_summary(run_backtest(positions, prices, c, execution))["annualized_return"]
        b = performance_summary(run_backtest(bh, prices, c, execution))["annualized_return"]
        return s - b

    if gap(0.0) <= 0:
        return 0.0
    if gap(hi) > 0:
        return np.nan
    lo = 0.0
    while hi - lo > tol:
        mid = 0.5 * (lo + hi)
        if gap(mid) > 0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)

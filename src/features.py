"""Causal feature engineering.

Every feature at date t uses only data dated <= t: trailing windows,
non-negative shifts and recursive EMAs (adjust=False). No negative shifts,
centered windows or backward fills are used anywhere in this module.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

FEATURE_NAMES = [
    "ret_0",
    "ret_lag_1",
    "ret_lag_2",
    "ret_lag_3",
    "ret_lag_5",
    "ma_gap_5",
    "ma_gap_10",
    "ma_gap_20",
    "ma_spread_5_20",
    "rsi_14",
    "macd",
    "macd_signal",
    "macd_hist",
    "vol_5",
    "vol_20",
    "vol_ratio_5_20",
    "volume_logchg",
    "volume_ratio_20",
]

FEATURE_GROUPS = {
    "returns": ["ret_0", "ret_lag_1", "ret_lag_2", "ret_lag_3", "ret_lag_5"],
    "trend": ["ma_gap_5", "ma_gap_10", "ma_gap_20", "ma_spread_5_20"],
    "momentum": ["rsi_14", "macd", "macd_signal", "macd_hist"],
    "volatility": ["vol_5", "vol_20", "vol_ratio_5_20"],
    "volume": ["volume_logchg", "volume_ratio_20"],
}


def sma(x: pd.Series, n: int) -> pd.Series:
    return x.rolling(n, min_periods=n).mean()


def ema(x: pd.Series, span: int) -> pd.Series:
    return x.ewm(span=span, adjust=False).mean()


def rsi(close: pd.Series, n: int = 14) -> pd.Series:
    """Wilder's RSI, in [0, 100]. Wilder smoothing = EMA with alpha = 1/n."""
    delta = close.diff()
    up = delta.clip(lower=0.0)
    down = (-delta).clip(lower=0.0)
    avg_up = up.ewm(alpha=1.0 / n, adjust=False, min_periods=n).mean()
    avg_down = down.ewm(alpha=1.0 / n, adjust=False, min_periods=n).mean()
    rs = avg_up / avg_down
    out = 100.0 - 100.0 / (1.0 + rs)
    return out.where(avg_down != 0, 100.0).where(avg_up.notna())


def macd(close: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9) -> pd.DataFrame:
    line = ema(close, fast) - ema(close, slow)
    sig = ema(line, signal)
    return pd.DataFrame({"macd": line, "signal": sig, "hist": line - sig})


def realized_vol(close: pd.Series, n: int, periods: int = 252) -> pd.Series:
    """Annualized sample standard deviation (ddof=1) of log returns over n days."""
    log_ret = np.log(close / close.shift(1))
    return log_ret.rolling(n, min_periods=n).std(ddof=1) * np.sqrt(periods)


def compute_features(ohlcv: pd.DataFrame) -> pd.DataFrame:
    """Return the 18 features, indexed like the input."""
    close = ohlcv["Close"].astype(float)
    volume = ohlcv["Volume"].astype(float)
    f = pd.DataFrame(index=ohlcv.index)

    ret = close.pct_change()
    f["ret_0"] = ret
    for k in (1, 2, 3, 5):
        f[f"ret_lag_{k}"] = ret.shift(k)

    for n in (5, 10, 20):
        f[f"ma_gap_{n}"] = close / sma(close, n) - 1.0
    f["ma_spread_5_20"] = sma(close, 5) / sma(close, 20) - 1.0

    f["rsi_14"] = rsi(close, 14) / 100.0

    m = macd(close)
    f["macd"] = m["macd"] / close
    f["macd_signal"] = m["signal"] / close
    f["macd_hist"] = m["hist"] / close

    f["vol_5"] = realized_vol(close, 5)
    f["vol_20"] = realized_vol(close, 20)
    f["vol_ratio_5_20"] = f["vol_5"] / f["vol_20"]

    f["volume_logchg"] = np.log(volume / volume.shift(1))
    f["volume_ratio_20"] = volume / sma(volume, 20) - 1.0

    f = f.replace([np.inf, -np.inf], np.nan)
    return f[FEATURE_NAMES]

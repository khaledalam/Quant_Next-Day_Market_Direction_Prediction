import numpy as np
import pandas as pd
import pytest


def make_ohlcv(n=400, start="2014-01-01", seed=0) -> pd.DataFrame:
    """Synthetic daily OHLCV on business days, internally consistent."""
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range(start, periods=n, name="Date")
    close = 2000 * np.exp(np.cumsum(rng.normal(0.0003, 0.01, n)))
    open_ = close * np.exp(rng.normal(0, 0.003, n))
    high = np.maximum(open_, close) * (1 + rng.uniform(0, 0.005, n))
    low = np.minimum(open_, close) * (1 - rng.uniform(0, 0.005, n))
    volume = rng.uniform(2e9, 5e9, n)
    return pd.DataFrame({"Open": open_, "High": high, "Low": low, "Close": close, "Volume": volume},
                        index=idx)


@pytest.fixture
def ohlcv():
    return make_ohlcv()


@pytest.fixture
def long_ohlcv():
    """Covers the full 2014-2024 study period."""
    n = len(pd.bdate_range("2014-01-01", "2024-12-31"))
    return make_ohlcv(n=n, start="2014-01-01", seed=1)

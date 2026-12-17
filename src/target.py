"""Label construction.

This is the only module in the project allowed to look forward in time.
"""

from __future__ import annotations

import pandas as pd


def make_target(close: pd.Series) -> pd.DataFrame:
    """Return y_t = 1[C_{t+1} > C_t] and the date on which each label is realized.

    The last row has no next close and is dropped explicitly (NaN > x is False
    in pandas, so without the drop it would silently be labelled 0).
    """
    next_close = close.shift(-1)
    label_date = pd.Series(close.index, index=close.index).shift(-1)
    out = pd.DataFrame(
        {
            "target": (next_close > close).astype(int),
            "label_date": label_date,
            "is_tie": (next_close == close),
        },
        index=close.index,
    )
    out = out[next_close.notna()]
    out["label_date"] = pd.to_datetime(out["label_date"])
    return out

import pandas as pd

from src.target import make_target


def test_label_definition_ties_and_last_row():
    idx = pd.bdate_range("2020-01-01", periods=5)
    close = pd.Series([100.0, 101.0, 101.0, 99.0, 102.0], index=idx)
    out = make_target(close)

    # last row has no next close -> dropped, not labelled 0
    assert list(out.index) == list(idx[:-1])
    # up, tie (-> 0), down, up
    assert out["target"].tolist() == [1, 0, 0, 1]
    assert out["is_tie"].tolist() == [False, True, False, False]


def test_label_date_is_next_trading_day():
    idx = pd.bdate_range("2020-01-01", periods=4)
    close = pd.Series([1.0, 2.0, 3.0, 4.0], index=idx)
    out = make_target(close)
    assert list(out["label_date"]) == list(idx[1:])

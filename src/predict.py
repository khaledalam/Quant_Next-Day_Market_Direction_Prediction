"""Ask the models: will the next trading day close higher or lower?

    python -m src.predict                        # S&P 500, using the latest close
    python -m src.predict --date 2024-12-17      # as if it were the evening of that day
    python -m src.predict --ticker AAPL          # any Yahoo Finance ticker

The four models are retrained on every day whose outcome was already known at
the close of the chosen date, with the hyperparameters selected in the study.
Nothing after that date is used. For a past date, the actual outcome is shown.
"""

from __future__ import annotations

import argparse
import json
import warnings
from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from src import config
from src.data import clean_ohlcv, fetch
from src.features import FEATURE_NAMES, compute_features
from src.models import PROBABILISTIC, build_model, classify, score
from src.target import make_target

warnings.filterwarnings("ignore")

LABELS = {"logistic_regression": "Logistic Regression", "svm": "SVM",
          "random_forest": "Random Forest", "xgboost": "XGBoost"}
FALLBACK_PARAMS = {  # used only if the study has not been run yet
    "logistic_regression": {"C": 0.001},
    "svm": {"C": 1, "gamma": 0.1},
    "random_forest": {"max_depth": 3, "min_samples_leaf": 20, "max_features": 0.5},
    "xgboost": {"n_estimators": 100, "learning_rate": 0.05, "max_depth": 3, "reg_lambda": 1},
}
NY = ZoneInfo("America/New_York")


def _drop_unfinished_day(prices: pd.DataFrame) -> pd.DataFrame:
    """During US market hours Yahoo returns today's bar so far; it is not a close yet."""
    now = datetime.now(NY)
    if prices.index[-1].date() == now.date() and (now.hour, now.minute) < (16, 15):
        return prices.iloc[:-1]
    return prices


def _load_params() -> dict:
    path = config.TABLES / "selected_params.json"
    return json.loads(path.read_text()) if path.exists() else FALLBACK_PARAMS


def _study_accuracy() -> str | None:
    path = config.TABLES / "test_metrics.csv"
    if not path.exists():
        return None
    m = pd.read_csv(path, index_col=0)
    acc = m.loc[config.MODEL_NAMES, "accuracy"].astype(float)
    base = float(m.loc["always_up", "accuracy"])
    return (f"In the 2023-2024 test, these models were right on {acc.min():.0%}-{acc.max():.0%} of days.\n"
            f"Simply guessing \"up\" every day was right on {base:.0%}.")


def predict(ticker: str = config.TICKER, date: str | None = None) -> None:
    is_index = ticker.startswith("^")
    prices = fetch(ticker, config.DOWNLOAD_START, auto_adjust=not is_index)
    prices, _ = clean_ohlcv(prices)
    prices = _drop_unfinished_day(prices)

    if date is None:
        as_of = prices.index[-1]
    else:
        wanted = pd.Timestamp(date)
        on_or_before = prices.index[prices.index <= wanted]
        if len(on_or_before) == 0:
            raise SystemExit(f"No trading data on or before {date}.")
        as_of = on_or_before[-1]

    features = compute_features(prices)
    labels = make_target(prices["Close"])
    data = features.join(labels, how="inner").dropna(subset=FEATURE_NAMES)
    # Train only on days whose outcome was known by the close of `as_of`.
    train = data[(data["label_date"] <= as_of) & (data.index >= prices.index[0] + pd.DateOffset(years=1))]
    if len(train) < 250:
        raise SystemExit(f"Only {len(train)} usable days of history before {as_of.date()}; need at least 250.")
    x_today = features.loc[[as_of], FEATURE_NAMES]
    if x_today.isna().any(axis=None):
        raise SystemExit(f"Not enough history to compute the indicators on {as_of.date()}.")

    params = _load_params()
    results = []
    for name in config.MODEL_NAMES:
        model = build_model(name, params[name]).fit(train[FEATURE_NAMES].to_numpy(), train["target"].to_numpy())
        s = float(score(model, name, x_today.to_numpy())[0])
        results.append((name, s, int(classify(np.array([s]), name)[0])))

    close = prices["Close"]
    i = prices.index.get_loc(as_of)
    day_ret = close.iloc[i] / close.iloc[i - 1] - 1
    ups = sum(r[2] for r in results)

    print()
    print(f"  {ticker}  -  prediction made after the close of {as_of:%a %d %b %Y}")
    print(f"  Close: {close.iloc[i]:,.2f}  ({day_ret:+.2%} that day)")
    print(f"  Models trained on {len(train):,} past days ({train.index[0]:%Y} to {as_of:%Y})")
    print()
    print(f"  {'Model':<22}{'Chance of up':<16}Says")
    for name, s, p in results:
        conf = f"{s:.1%}" if name in PROBABILISTIC else f"score {s:+.2f}"
        print(f"  {LABELS[name]:<22}{conf:<16}{'UP' if p else 'DOWN'}")
    vote = "UP" if ups > 2 else "DOWN" if ups < 2 else "SPLIT (2-2)"
    print()
    print(f"  Majority vote for the next trading day: {vote}  ({ups} of 4 say up)")

    if i + 1 < len(prices):
        nxt = close.iloc[i + 1]
        move = nxt / close.iloc[i] - 1
        actual = "UP" if move > 0 else "DOWN"
        print()
        print(f"  What actually happened on {prices.index[i + 1]:%a %d %b %Y}: "
              f"{nxt:,.2f} ({move:+.2%}) -> {actual}")
        if vote != "SPLIT (2-2)":
            print(f"  The vote was {'RIGHT' if vote == actual else 'WRONG'}.")

    print()
    note = _study_accuracy()
    if note:
        if ticker != config.TICKER:
            note += f"\n(Those figures are for the S&P 500; {ticker} was not part of the study.)"
        print("  Reality check: " + note.replace("\n", "\n  "))
    print("  Treat this as close to a coin flip. It is not investment advice.")
    print()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Next-day up/down prediction from the four models.")
    ap.add_argument("--ticker", default=config.TICKER, help="Yahoo Finance symbol, e.g. ^GSPC, SPY, AAPL")
    ap.add_argument("--date", help="YYYY-MM-DD; predict as of that day's close (default: latest close)")
    a = ap.parse_args()
    try:
        predict(a.ticker, a.date)
    except RuntimeError as e:
        raise SystemExit(f"\n  {e}\n")

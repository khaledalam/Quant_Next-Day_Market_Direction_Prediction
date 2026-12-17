"""Data download, frozen snapshot, validation and cleaning ."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from src import config

OHLCV = ["Open", "High", "Low", "Close", "Volume"]


def _sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(ticker: str, start: str, end_exclusive: str | None = None, auto_adjust: bool = False) -> pd.DataFrame:
    """Daily OHLCV from Yahoo Finance. Use auto_adjust=True for single stocks so that
    splits and dividends do not show up as fake price jumps."""
    import yfinance as yf

    raw = yf.download(
        ticker,
        start=start,
        end=end_exclusive,
        interval="1d",
        auto_adjust=auto_adjust,
        progress=False,
        threads=False,
    )
    if raw is None or raw.empty:
        raise RuntimeError(f"No data for '{ticker}'. Check the ticker symbol and your internet connection.")
    if isinstance(raw.columns, pd.MultiIndex):  # newer yfinance: (field, ticker)
        raw.columns = raw.columns.get_level_values(0)
    raw = raw[OHLCV].copy()
    raw.index = pd.to_datetime(raw.index).tz_localize(None)
    raw.index.name = "Date"
    return raw


def download_raw(refresh: bool = False) -> pd.DataFrame:
    """Download ^GSPC once and freeze it to data/raw. Re-downloads only if refresh=True."""
    if config.RAW_FILE.exists() and not refresh:
        return load_raw()

    import yfinance as yf

    end_exclusive = (pd.Timestamp(config.DOWNLOAD_END) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    raw = fetch(config.TICKER, config.DOWNLOAD_START, end_exclusive, auto_adjust=False)

    config.DATA_RAW.mkdir(parents=True, exist_ok=True)
    raw.to_csv(config.RAW_FILE)
    metadata = {
        "ticker": config.TICKER,
        "start": config.DOWNLOAD_START,
        "end_inclusive": config.DOWNLOAD_END,
        "downloaded_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "yfinance_version": yf.__version__,
        "rows": int(len(raw)),
        "first_date": str(raw.index.min().date()),
        "last_date": str(raw.index.max().date()),
        "file": config.RAW_FILE.name,
        "sha256": _sha256(config.RAW_FILE),
    }
    config.RAW_METADATA.write_text(json.dumps(metadata, indent=2))
    return load_raw()


def load_raw(verify: bool = True) -> pd.DataFrame:
    """Read the frozen snapshot, optionally checking it against the recorded checksum."""
    if verify:
        meta = json.loads(config.RAW_METADATA.read_text())
        actual = _sha256(config.RAW_FILE)
        if actual != meta["sha256"]:
            raise ValueError(
                f"Raw snapshot checksum mismatch ({actual} != {meta['sha256']}); "
                "the frozen data file was modified."
            )
    df = pd.read_csv(config.RAW_FILE, index_col="Date", parse_dates=["Date"])
    return df[OHLCV]


def validate_ohlcv(df: pd.DataFrame) -> dict:
    """Run the data-quality checks and return a report. Does not modify the data."""
    report: dict = {"rows": int(len(df))}
    idx = df.index
    report["duplicate_dates"] = int(idx.duplicated().sum())
    report["index_strictly_increasing"] = bool(idx.is_monotonic_increasing and not idx.has_duplicates)

    prices = df[["Open", "High", "Low", "Close"]]
    report["rows_missing_price"] = int(prices.isna().any(axis=1).sum())
    report["rows_nonpositive_price"] = int((prices <= 0).any(axis=1).sum())

    lo_bad = df["Low"] > df[["Open", "Close"]].min(axis=1) + 1e-9
    hi_bad = df["High"] < df[["Open", "Close"]].max(axis=1) - 1e-9
    report["rows_ohlc_inconsistent"] = int((lo_bad | hi_bad).sum())

    vol = df["Volume"]
    report["volume_missing_or_zero"] = int((vol.isna() | (vol <= 0)).sum())

    ret = df["Close"].pct_change()
    large = ret[ret.abs() > config.LARGE_MOVE_THRESHOLD]
    report["large_moves"] = {str(d.date()): round(float(r), 4) for d, r in large.items()}

    per_year = df.groupby(df.index.year).size()
    report["rows_per_year"] = {int(y): int(n) for y, n in per_year.items()}

    open_eq_prev_close = np.isclose(df["Open"].iloc[1:].values, df["Close"].shift(1).iloc[1:].values)
    report["share_open_equals_prev_close"] = float(open_eq_prev_close.mean())
    return report


def clean_ohlcv(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Sort, de-duplicate and handle missing values. Never fills backwards."""
    log: dict = {}
    out = df.sort_index()
    out = out[~out.index.duplicated(keep="last")]

    prices = out[["Open", "High", "Low", "Close"]]
    bad = prices.isna().any(axis=1) | (prices <= 0).any(axis=1)
    log["rows_dropped_bad_price"] = int(bad.sum())
    out = out[~bad].copy()

    vol = out["Volume"].astype(float).where(out["Volume"] > 0)
    n_missing = int(vol.isna().sum())
    vol_filled = vol.ffill(limit=config.VOLUME_FFILL_LIMIT)  # past-only fill
    log["volume_values_forward_filled"] = int(n_missing - vol_filled.isna().sum())
    log["volume_values_still_missing"] = int(vol_filled.isna().sum())
    log["volume_unreliable"] = bool(n_missing / max(len(out), 1) > config.VOLUME_UNRELIABLE_SHARE)
    out["Volume"] = vol_filled
    return out, log

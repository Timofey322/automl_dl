"""Open-minute OHLC panel. Swings use mid high and mid low."""

from __future__ import annotations

import numpy as np
import pandas as pd
from config import ASSETS, DATA_DIR, START, TRAIN_FRACTION, VAL_FRACTION

NY = "America/New_York"


def is_open(timestamps: pd.DatetimeIndex) -> np.ndarray:
    local = timestamps.tz_convert(NY)
    minute = np.asarray(local.hour) * 60 + np.asarray(local.minute)
    dow = np.asarray(local.dayofweek)
    halt = (minute >= 16 * 60 + 15) & (minute < 18 * 60)
    saturday = dow == 5
    sunday = (dow == 6) & (minute < 18 * 60)
    friday = (dow == 4) & (minute >= 16 * 60 + 15)
    return ~(saturday | sunday | friday | halt)


def _read(asset: str, side: str, start: pd.Timestamp) -> pd.DataFrame:
    path = DATA_DIR / f"{asset}_m1_{side}.csv"
    frame = pd.read_csv(path, usecols=["timestamp", "high", "low", "close", "volume"])
    stamp = pd.to_datetime(frame["timestamp"], unit="ms", utc=True)
    keep = stamp >= start
    out = frame.loc[keep, ["high", "low", "close", "volume"]].copy()
    out.index = stamp[keep]
    return out[~out.index.duplicated(keep="last")].sort_index()


def load_panel() -> dict[str, np.ndarray | pd.DatetimeIndex]:
    start = pd.Timestamp(START, tz="UTC")
    highs: list[pd.Series] = []
    lows: list[pd.Series] = []
    closes: list[pd.Series] = []
    spreads: list[pd.Series] = []
    volumes: list[pd.Series] = []
    for asset in ASSETS:
        bid = _read(asset, "bid", start)
        ask = _read(asset, "ask", start)
        both = bid.join(ask, how="inner", lsuffix="_bid", rsuffix="_ask")
        mid_close = (both["close_bid"] + both["close_ask"]) / 2.0
        mid_high = (both["high_bid"] + both["high_ask"]) / 2.0
        mid_low = (both["low_bid"] + both["low_ask"]) / 2.0
        spread = (both["close_ask"] - both["close_bid"]) / mid_close
        volume = both["volume_bid"] + both["volume_ask"]
        highs.append(mid_high.rename(asset))
        lows.append(mid_low.rename(asset))
        closes.append(mid_close.rename(asset))
        spreads.append(spread.rename(asset))
        volumes.append(volume.rename(asset))
    close = pd.concat(closes, axis=1, join="inner").sort_index()
    high = pd.concat(highs, axis=1).reindex(close.index)
    low = pd.concat(lows, axis=1).reindex(close.index)
    spread = pd.concat(spreads, axis=1).reindex(close.index)
    volume = pd.concat(volumes, axis=1).reindex(close.index)
    opened = is_open(close.index)
    close, high, low = close.loc[opened], high.loc[opened], low.loc[opened]
    spread, volume = spread.loc[opened], volume.loc[opened]
    return {
        "index": close.index,
        "high": high.to_numpy(np.float64),
        "low": low.to_numpy(np.float64),
        "close": close.to_numpy(np.float64),
        "spread": spread.to_numpy(np.float64),
        "volume": volume.to_numpy(np.float64),
    }


def split_bounds(index: pd.DatetimeIndex) -> tuple[pd.Timestamp, pd.Timestamp]:
    span = index[-1] - index[0]
    val_start = index[0] + span * TRAIN_FRACTION
    test_start = index[0] + span * (TRAIN_FRACTION + VAL_FRACTION)
    return val_start, test_start

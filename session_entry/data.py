"""Open-minute panel for the four index CFDs.

Closed minutes stay out of the series. A bar that follows a gap keeps the real
price jump, and that jump is divided by sqrt(minutes in the gap) before it
enters the network. The trade label keeps the raw log return: that is the pnl.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from config import ASSETS, DATA_DIR, Config

NY = "America/New_York"


def is_open(timestamps: pd.DatetimeIndex) -> np.ndarray:
    """True when the Dukascopy index clock is quoting. timestamps are New York."""
    if timestamps.tz is None:
        raise ValueError("timestamps need a timezone")
    local = timestamps.tz_convert(NY)
    minute_of_day = np.asarray(local.hour) * 60 + np.asarray(local.minute)
    dow = np.asarray(local.dayofweek)
    halt = (minute_of_day >= 16 * 60 + 15) & (minute_of_day < 18 * 60)
    saturday = dow == 5
    sunday_closed = (dow == 6) & (minute_of_day < 18 * 60)
    friday_halt = (dow == 4) & (minute_of_day >= 16 * 60 + 15)
    return ~(saturday | sunday_closed | friday_halt | halt)


def _read_side(asset: str, side: str, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    path = DATA_DIR / f"{asset}_m1_{side}.csv"
    if not path.exists():
        raise FileNotFoundError(path)
    frame = pd.read_csv(path, usecols=["timestamp", "close", "volume"])
    stamp = pd.to_datetime(frame["timestamp"], unit="ms", utc=True)
    keep = (stamp >= start) & (stamp < end)
    out = pd.DataFrame(
        {
            "close": frame.loc[keep, "close"].to_numpy(np.float64),
            "volume": frame.loc[keep, "volume"].to_numpy(np.float64),
        },
        index=stamp[keep],
    )
    return out[~out.index.duplicated(keep="last")].sort_index()


def load_panel(cfg: Config) -> pd.DataFrame:
    """Inner join of the four mids on open minutes. Columns are a flat channel list."""
    start = pd.Timestamp(cfg.start, tz="UTC")
    end = pd.Timestamp.now(tz="UTC") + pd.Timedelta(days=1)
    mids: list[pd.Series] = []
    spreads: list[pd.Series] = []
    volumes: list[pd.Series] = []
    for asset in ASSETS:
        bid = _read_side(asset, "bid", start, end)
        ask = _read_side(asset, "ask", start, end)
        both = bid.join(ask, how="inner", lsuffix="_bid", rsuffix="_ask")
        mid = (both["close_bid"] + both["close_ask"]) / 2.0
        spread = (both["close_ask"] - both["close_bid"]) / mid
        volume = both["volume_bid"] + both["volume_ask"]
        mids.append(mid.rename(asset))
        spreads.append(spread.rename(asset))
        volumes.append(volume.rename(asset))
    mid = pd.concat(mids, axis=1, join="inner").sort_index()
    spread = pd.concat(spreads, axis=1).reindex(mid.index)
    volume = pd.concat(volumes, axis=1).reindex(mid.index)
    open_row = is_open(mid.index)
    mid = mid.loc[open_row]
    spread = spread.loc[open_row]
    volume = volume.loc[open_row]
    return _channels(mid, spread, volume, cfg)


def _channels(
    mid: pd.DataFrame, spread: pd.DataFrame, volume: pd.DataFrame, cfg: Config
) -> pd.DataFrame:
    dt_minutes = mid.index.to_series().diff().dt.total_seconds().div(60.0).to_numpy().copy()
    dt_minutes[0] = np.nan
    log_ret = np.log(mid.to_numpy() / np.roll(mid.to_numpy(), 1, axis=0))
    log_ret[0] = np.nan
    scaled = log_ret / np.sqrt(dt_minutes)[:, None]
    segment = np.cumsum(np.nan_to_num(dt_minutes, nan=0.0) > cfg.gap_break_minutes)
    vol = _causal_vol(scaled, segment, cfg.vol_span)
    feature_ret = np.clip(scaled / vol, -cfg.clip, cfg.clip)
    rel_volume = _relative_volume(volume.to_numpy(), segment, cfg.vol_span)
    # Label is the raw next-bar log return. Feature rows stay causal: row t
    # does not contain the return that row earns.
    next_ret = np.vstack([log_ret[1:], np.full((1, log_ret.shape[1]), np.nan)])
    frame = pd.DataFrame(index=mid.index)
    for j, asset in enumerate(mid.columns):
        frame[f"ret_{asset}"] = feature_ret[:, j]
        frame[f"next_{asset}"] = next_ret[:, j]
        frame[f"spread_{asset}"] = spread[asset].to_numpy()
        frame[f"volrel_{asset}"] = rel_volume[:, j]
    frame["segment"] = segment
    frame["dt_minutes"] = dt_minutes
    return frame


def _causal_vol(scaled: np.ndarray, segment: np.ndarray, span: int) -> np.ndarray:
    vol = np.full(scaled.shape, np.nan)
    for seg in np.unique(segment):
        rows = np.flatnonzero(segment == seg)
        series = pd.DataFrame(scaled[rows])
        vol[rows] = series.ewm(span=span, min_periods=span).std().shift(1).to_numpy()
    return vol


def _relative_volume(volume: np.ndarray, segment: np.ndarray, span: int) -> np.ndarray:
    relative = np.full(volume.shape, np.nan)
    for seg in np.unique(segment):
        rows = np.flatnonzero(segment == seg)
        series = pd.DataFrame(volume[rows])
        baseline = series.ewm(span=span, min_periods=span).mean().shift(1)
        relative[rows] = (series / baseline).to_numpy()
    return relative


@dataclass(frozen=True)
class Samples:
    """Windows ending at `index`. x is [N, 12, window]."""

    x: np.ndarray
    next_ret: np.ndarray
    spread: np.ndarray
    index: pd.DatetimeIndex
    label_time: pd.DatetimeIndex


def iter_samples(frame: pd.DataFrame, cfg: Config, stride: int) -> Samples:
    assets = [column.removeprefix("ret_") for column in frame.columns if column.startswith("ret_")]
    ret = frame[[f"ret_{a}" for a in assets]].to_numpy(np.float32)
    spr = frame[[f"spread_{a}" for a in assets]].to_numpy(np.float32)
    volrel = frame[[f"volrel_{a}" for a in assets]].to_numpy(np.float32)
    nxt = frame[[f"next_{a}" for a in assets]].to_numpy(np.float32)
    segment = frame["segment"].to_numpy()
    window = cfg.window
    count = len(frame)
    if count <= window:
        raise ValueError("series is shorter than the window")
    channels = np.concatenate([ret, spr, volrel], axis=1)
    finite = np.isfinite(channels).all(axis=1) & np.isfinite(nxt).all(axis=1)
    change = np.zeros(count, dtype=np.int32)
    change[1:] = segment[1:] != segment[:-1]
    change_sum = np.cumsum(change)
    finite_sum = np.cumsum(finite.astype(np.int32))
    ends = np.arange(window - 1, count - 1, stride)
    starts = ends - window + 1
    same_segment = (change_sum[ends + 1] - change_sum[starts]) == 0
    finite_before = np.zeros(count + 1, dtype=np.int32)
    finite_before[1:] = finite_sum
    all_finite = (finite_before[ends + 1] - finite_before[starts]) == window
    ends = ends[same_segment & all_finite]
    if len(ends) == 0:
        raise ValueError("no complete windows")
    view = np.lib.stride_tricks.sliding_window_view(channels, window, axis=0)
    x = np.ascontiguousarray(view[ends - (window - 1)])
    return Samples(
        x=x,
        next_ret=nxt[ends],
        spread=spr[ends],
        index=frame.index[ends],
        label_time=frame.index[ends + 1],
    )


def split_bounds(index: pd.DatetimeIndex, cfg: Config) -> tuple[pd.Timestamp, pd.Timestamp]:
    """Val and test are fractions of the calendar span, measured from the first bar."""
    span = index[-1] - index[0]
    val_start = index[0] + span * cfg.train_fraction
    test_start = index[0] + span * (cfg.train_fraction + cfg.val_fraction)
    return val_start, test_start

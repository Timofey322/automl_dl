"""Twelve causal channels at each open minute, same definition as the first architecture."""

from __future__ import annotations

import numpy as np
import pandas as pd
from config import WINDOW


def channel_cube(
    close: np.ndarray, spread: np.ndarray, volume: np.ndarray, index: pd.DatetimeIndex
) -> np.ndarray:
    dt = index.to_series().diff().dt.total_seconds().div(60.0).to_numpy().copy()
    dt[0] = np.nan
    log_ret = np.log(close / np.roll(close, 1, axis=0))
    log_ret[0] = np.nan
    scaled = log_ret / np.sqrt(dt)[:, None]
    vol = pd.DataFrame(scaled).ewm(span=1335, min_periods=1335).std().shift(1).to_numpy()
    ret = np.clip(scaled / vol, -10.0, 10.0)
    base = pd.DataFrame(volume).ewm(span=1335, min_periods=1335).mean().shift(1).to_numpy()
    rel = volume / base
    return np.concatenate([ret, spread, rel], axis=1).astype(np.float32)


def windows_at(channels: np.ndarray, times: np.ndarray) -> np.ndarray:
    out = np.empty((len(times), channels.shape[1], WINDOW), np.float32)
    for i, t in enumerate(times):
        start = int(t) - WINDOW + 1
        out[i] = channels[start : int(t) + 1].T
    return out

"""Causal swing SMT and the confirmed-swing control."""

from __future__ import annotations

import numpy as np
import pandas as pd
from config import PAIR_TOLERANCE, SWING


def swing_flags(
    high: np.ndarray, low: np.ndarray, swing: int = SWING
) -> tuple[np.ndarray, np.ndarray]:
    """Swing at i is known only at i + swing. high and low are 1-d."""
    series_h = pd.Series(high)
    series_l = pd.Series(low)
    left_h = series_h.shift(1).rolling(swing).max().to_numpy()
    right_h = series_h.rolling(swing).max().shift(-swing).to_numpy()
    left_l = series_l.shift(1).rolling(swing).min().to_numpy()
    right_l = series_l.rolling(swing).min().shift(-swing).to_numpy()
    is_high = (high > left_h) & (high > right_h)
    is_low = (low < left_l) & (low < right_l)
    is_high[:swing] = False
    is_low[:swing] = False
    is_high[-swing:] = False
    is_low[-swing:] = False
    return is_high, is_low


def _prev_extreme(flag: np.ndarray, price: np.ndarray) -> np.ndarray:
    """Previous swing price known at each swing index. nan if none."""
    prev = np.full(len(price), np.nan)
    last = np.nan
    for i in np.flatnonzero(flag):
        prev[i] = last
        last = price[i]
    return prev


def find_events(
    high: np.ndarray,
    low: np.ndarray,
    swing: int = SWING,
    tolerance: int = PAIR_TOLERANCE,
    leg: str = "sweeper",
) -> dict[str, np.ndarray]:
    """One event per confirmation bar. kind 1 is SMT, 0 is the control."""
    n_bars, n_assets = high.shape
    highs = []
    lows = []
    prev_high = []
    prev_low = []
    for asset in range(n_assets):
        is_high, is_low = swing_flags(high[:, asset], low[:, asset], swing)
        highs.append(is_high)
        lows.append(is_low)
        prev_high.append(_prev_extreme(is_high, high[:, asset]))
        prev_low.append(_prev_extreme(is_low, low[:, asset]))

    # signal_at[t] collects candidates confirmed at t
    buckets: dict[int, list[tuple[float, int, int, int]]] = {}
    for a in range(n_assets):
        for b in range(a + 1, n_assets):
            _pair_side(
                buckets,
                highs,
                prev_high,
                high,
                a,
                b,
                side=-1,
                extreme="high",
                swing=swing,
                tolerance=tolerance,
                leg=leg,
            )
            _pair_side(
                buckets,
                lows,
                prev_low,
                low,
                a,
                b,
                side=1,
                extreme="low",
                swing=swing,
                tolerance=tolerance,
                leg=leg,
            )

    times: list[int] = []
    assets: list[int] = []
    sides: list[int] = []
    kinds: list[int] = []
    stops: list[float] = []
    for t in sorted(buckets):
        sides_here = {item[2] for item in buckets[t]}
        if len(sides_here) != 1:
            continue
        best = max(buckets[t], key=lambda item: item[0])
        times.append(t)
        assets.append(best[1])
        sides.append(best[2])
        kinds.append(best[3])
        stops.append(best[4])
    return {
        "time": np.asarray(times, dtype=np.int32),
        "asset": np.asarray(assets, dtype=np.int32),
        "side": np.asarray(sides, dtype=np.int32),
        "kind": np.asarray(kinds, dtype=np.int32),
        "stop": np.asarray(stops, dtype=np.float64),
    }


def _pair_side(
    buckets: dict[int, list[tuple[float, int, int, int, float]]],
    flags: list[np.ndarray],
    prev: list[np.ndarray],
    price: np.ndarray,
    a: int,
    b: int,
    side: int,
    extreme: str,
    swing: int,
    tolerance: int,
    leg: str,
) -> None:
    idx_a = np.flatnonzero(flags[a])
    idx_b = np.flatnonzero(flags[b])
    if len(idx_a) == 0 or len(idx_b) == 0:
        return
    for i in idx_a:
        if not np.isfinite(prev[a][i]):
            continue
        swept_a = price[i, a] > prev[a][i] if extreme == "high" else price[i, a] < prev[a][i]
        left = int(np.searchsorted(idx_b, i - tolerance, side="left"))
        right = int(np.searchsorted(idx_b, i + tolerance, side="right"))
        for j in idx_b[left:right]:
            if not np.isfinite(prev[b][j]):
                continue
            swept_b = (
                price[j, b] > prev[b][j] if extreme == "high" else price[j, b] < prev[b][j]
            )
            confirm = max(int(i), int(j)) + swing
            if swept_a and not swept_b:
                extension = abs(price[i, a] / prev[a][i] - 1.0)
                if leg == "laggard":
                    asset, stop = b, float(price[j, b])
                else:
                    asset, stop = a, float(price[i, a])
                buckets.setdefault(confirm, []).append((extension, asset, side, 1, stop))
            elif swept_b and not swept_a:
                extension = abs(price[j, b] / prev[b][j] - 1.0)
                if leg == "laggard":
                    asset, stop = a, float(price[i, a])
                else:
                    asset, stop = b, float(price[j, b])
                buckets.setdefault(confirm, []).append((extension, asset, side, 1, stop))
            elif swept_a and swept_b:
                ext_a = abs(price[i, a] / prev[a][i] - 1.0)
                ext_b = abs(price[j, b] / prev[b][j] - 1.0)
                if ext_a >= ext_b:
                    buckets.setdefault(confirm, []).append(
                        (ext_a, a, side, 0, float(price[i, a]))
                    )
                else:
                    buckets.setdefault(confirm, []).append(
                        (ext_b, b, side, 0, float(price[j, b]))
                    )

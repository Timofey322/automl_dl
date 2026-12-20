"""Barrier outcome of one event. Entry is the confirmation close."""

from __future__ import annotations

import numpy as np
import pandas as pd
from config import BE_R, MAX_BARS, MIN_R_SPREADS, TAKE_R

NY = "America/New_York"


def simulate(
    events: dict[str, np.ndarray],
    high: np.ndarray,
    low: np.ndarray,
    close: np.ndarray,
    spread: np.ndarray,
    index: pd.DatetimeIndex,
    take_r: float = TAKE_R,
    be_r: float = BE_R,
    max_bars: int = MAX_BARS,
    min_r_spreads: float = MIN_R_SPREADS,
) -> dict[str, np.ndarray]:
    local = index.tz_convert(NY)
    minute = np.asarray(local.hour) * 60 + np.asarray(local.minute)
    n = len(close)
    rows: list[int] = []
    exits: list[int] = []
    nets: list[float] = []
    reasons: list[int] = []
    busy_until = -1
    for k, t in enumerate(events["time"]):
        t = int(t)
        if t <= busy_until or t + 1 >= n:
            continue
        asset = int(events["asset"][k])
        side = int(events["side"][k])
        entry = float(close[t, asset])
        stop = float(events["stop"][k])
        spr = float(spread[t, asset])
        if not np.isfinite(entry) or not np.isfinite(stop) or not np.isfinite(spr) or spr < 0:
            continue
        risk = (stop - entry) if side < 0 else (entry - stop)
        if risk <= 0 or risk < min_r_spreads * spr * entry:
            continue
        result = _walk(
            side,
            entry,
            stop,
            risk,
            spr,
            asset,
            t,
            high,
            low,
            close,
            spread,
            minute,
            n,
            take_r,
            be_r,
            max_bars,
        )
        if result is None:
            continue
        exit_i, net, reason = result
        rows.append(k)
        exits.append(exit_i)
        nets.append(net)
        reasons.append(reason)
        busy_until = exit_i
    return {
        "event": np.asarray(rows, dtype=np.int32),
        "exit": np.asarray(exits, dtype=np.int32),
        "net": np.asarray(nets, dtype=np.float64),
        "reason": np.asarray(reasons, dtype=np.int32),
    }


def _walk(
    side: int,
    entry: float,
    stop: float,
    risk: float,
    spread_in: float,
    asset: int,
    t: int,
    high: np.ndarray,
    low: np.ndarray,
    close: np.ndarray,
    spread: np.ndarray,
    minute: np.ndarray,
    n: int,
    take_r: float,
    be_r: float,
    max_bars: int,
) -> tuple[int, float, int] | None:
    take = entry - take_r * risk if side < 0 else entry + take_r * risk
    armed = False
    be_stop = entry - 2.0 * spread_in * entry if side < 0 else entry + 2.0 * spread_in * entry
    last = min(n - 1, t + max_bars)
    for i in range(t + 1, last + 1):
        hi = float(high[i, asset])
        lo = float(low[i, asset])
        if not np.isfinite(hi) or not np.isfinite(lo):
            return None
        stop_now = be_stop if armed else stop
        hit_stop = hi >= stop_now if side < 0 else lo <= stop_now
        hit_take = lo <= take if side < 0 else hi >= take
        if hit_stop:
            return i, _net(side, entry, stop_now, spread_in, float(spread[i, asset])), 0
        if hit_take:
            return i, _net(side, entry, take, spread_in, float(spread[i, asset])), 1
        if be_r > 0:
            arm = lo <= entry - be_r * risk if side < 0 else hi >= entry + be_r * risk
            if arm:
                armed = True
        halt = minute[i] >= 16 * 60 + 14
        if halt or i == last:
            px = float(close[i, asset])
            return i, _net(side, entry, px, spread_in, float(spread[i, asset])), 2
    return None


def _net(side: int, entry: float, exit_px: float, spread_in: float, spread_out: float) -> float:
    if not np.isfinite(exit_px) or not np.isfinite(spread_out):
        return float("nan")
    return side * (exit_px / entry - 1.0) - spread_in - max(spread_out, 0.0)

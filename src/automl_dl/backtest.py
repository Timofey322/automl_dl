"""Trade execution on triple-barrier outcomes and significance tests for strategies."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]


@dataclass(frozen=True)
class BarrierOutcomes:
    label: FloatArray
    long_ret: FloatArray
    short_ret: FloatArray
    offset: IntArray


def barrier_outcomes(frame: pd.DataFrame, k: float, horizon: int) -> BarrierOutcomes:
    """First touch of symmetric ``k * atr`` barriers, booked as executed trades.

    A long exits at the upper barrier (take) or the lower one (stop); a short is the
    mirror image. A bar that opens beyond a barrier fills at its open. When both
    barriers are inside one bar the order is unknown and the trade is booked at its
    stop with label 0. Without a touch the trade closes at the horizon close.
    The last ``horizon`` rows and rows without a positive ATR have no outcome.
    """
    if horizon <= 0 or k <= 0:
        raise ValueError("k and horizon must be positive")
    open_ = frame["open"].to_numpy(np.float64)
    high = frame["high"].to_numpy(np.float64)
    low = frame["low"].to_numpy(np.float64)
    close = frame["close"].to_numpy(np.float64)
    atr = frame["atr"].to_numpy(np.float64)
    n = len(close)
    upper = close + k * atr
    lower = close - k * atr
    valid = np.isfinite(atr) & (atr > 0)
    valid[max(n - horizon, 0) :] = False
    label = np.zeros(n)
    long_px = np.full(n, np.nan)
    short_px = np.full(n, np.nan)
    offset = np.full(n, horizon, dtype=np.int64)
    done = np.zeros(n, dtype=bool)
    for step in range(1, min(horizon, n - 1) + 1):
        m = n - step
        bar_open = np.full(n, np.nan)
        bar_open[:m] = open_[step:]
        hit_up = np.zeros(n, dtype=bool)
        hit_dn = np.zeros(n, dtype=bool)
        hit_up[:m] = high[step:] >= upper[:m]
        hit_dn[:m] = low[step:] <= lower[:m]
        new = valid & ~done & (hit_up | hit_dn)
        both = new & hit_up & hit_dn
        only_up = new & hit_up & ~hit_dn
        only_dn = new & hit_dn & ~hit_up
        up_fill = np.fmax(upper, bar_open)
        dn_fill = np.fmin(lower, bar_open)
        long_px[only_up] = up_fill[only_up]
        long_px[only_dn | both] = dn_fill[only_dn | both]
        short_px[only_dn] = dn_fill[only_dn]
        short_px[only_up | both] = up_fill[only_up | both]
        label[only_up] = 1
        label[only_dn] = -1
        offset[new] = step
        done |= new
    timeout = valid & ~done
    horizon_close = np.full(n, np.nan)
    if n > horizon:
        horizon_close[: n - horizon] = close[horizon:]
    long_px[timeout] = horizon_close[timeout]
    short_px[timeout] = horizon_close[timeout]
    label[~valid] = np.nan
    long_px[~valid] = np.nan
    short_px[~valid] = np.nan
    return BarrierOutcomes(
        label=label,
        long_ret=np.log(long_px / close),
        short_ret=np.log(close / short_px),
        offset=offset,
    )


def close_barrier_outcomes(
    close: FloatArray, scale: FloatArray, k: float, horizon: int
) -> BarrierOutcomes:
    """First touch of ``close +- k * scale`` by the price path itself (no highs or lows).

    The trade exits at the first observed price at or beyond a barrier, so a jump
    through a barrier fills at the observed price, and both barriers can never be hit
    at once. ``scale`` is in price units.
    """
    path = pd.DataFrame({"open": close, "high": close, "low": close, "close": close})
    path["atr"] = scale
    return barrier_outcomes(path, k, horizon)


def path_trade_outcomes(
    close: FloatArray,
    entries: IntArray,
    width: FloatArray,
    horizon: int,
    chunk: int = 4096,
) -> tuple[FloatArray, IntArray]:
    """Log return of the price from each entry to its exit, and the exit offset.

    Barriers are symmetric at ``+-width`` (log units) around the entry close and are
    checked on ``close[entry + 1 .. entry + horizon]``. The exit is the first observed
    price at or beyond a barrier, otherwise the close at the horizon. A long earns the
    returned value and a short its negative. Entries without a full horizon get NaN.
    """
    if horizon <= 0:
        raise ValueError("horizon must be positive")
    entries = np.asarray(entries, dtype=np.int64)
    width = np.asarray(width, dtype=np.float64)
    out = np.full(len(entries), np.nan)
    offset = np.full(len(entries), horizon, dtype=np.int64)
    log_close = np.log(np.asarray(close, dtype=np.float64))
    ok = (entries + horizon < len(close)) & np.isfinite(width) & (width > 0)
    steps = np.arange(1, horizon + 1)
    for begin in range(0, len(entries), chunk):
        idx = np.flatnonzero(ok[begin : begin + chunk]) + begin
        if not len(idx):
            continue
        e = entries[idx]
        path = log_close[e[:, None] + steps] - log_close[e][:, None]
        hit = np.abs(path) >= width[idx][:, None]
        first = np.where(hit.any(axis=1), hit.argmax(axis=1), horizon - 1)
        out[idx] = path[np.arange(len(idx)), first]
        offset[idx] = first + 1
    return out, offset


def make_signal(
    prob: FloatArray,
    atr_pct: FloatArray,
    k: float,
    threshold: float,
    side: str = "both",
) -> IntArray:
    """Trade when the expected barrier move ``(p_long - p_short) * k * atr`` beats a threshold.

    ``prob`` columns are SHORT, FLAT, LONG.
    """
    expected = (prob[:, 2] - prob[:, 0]) * k * atr_pct
    signal = np.where(expected > threshold, 1, np.where(expected < -threshold, -1, 0))
    if side == "long":
        signal[signal < 0] = 0
    elif side == "short":
        signal[signal > 0] = 0
    elif side != "both":
        raise ValueError(f"unknown side {side!r}")
    return signal.astype(np.int64)


def simulate(
    signal: IntArray,
    long_ret: FloatArray,
    short_ret: FloatArray,
    offset: IntArray,
    cost: float,
) -> tuple[IntArray, IntArray, FloatArray]:
    """One position at a time; a new entry is allowed from the exit bar on.

    Returns entry positions, sides and net log returns of the executed trades.
    Signals on rows without an outcome are skipped.
    """
    entries: list[int] = []
    sides: list[int] = []
    returns: list[float] = []
    free_from = 0
    for i in np.flatnonzero(signal):
        if i < free_from:
            continue
        gross = long_ret[i] if signal[i] > 0 else short_ret[i]
        if not np.isfinite(gross):
            continue
        entries.append(int(i))
        sides.append(int(signal[i]))
        returns.append(float(gross) - cost)
        free_from = int(i) + int(offset[i])
    return (
        np.array(entries, dtype=np.int64),
        np.array(sides, dtype=np.int64),
        np.array(returns, dtype=np.float64),
    )


def stationary_bootstrap_indices(
    n: int, mean_block: float, draws: int, rng: np.random.Generator
) -> IntArray:
    """Politis-Romano stationary bootstrap: ``draws`` index paths of length ``n``."""
    if n <= 0:
        raise ValueError("n must be positive")
    p_new = 1.0 / mean_block
    out = np.empty((draws, n), dtype=np.int64)
    out[:, 0] = rng.integers(0, n, size=draws)
    restart = rng.random((draws, n)) < p_new
    fresh = rng.integers(0, n, size=(draws, n))
    for t in range(1, n):
        cont = (out[:, t - 1] + 1) % n
        out[:, t] = np.where(restart[:, t], fresh[:, t], cont)
    return out


def bootstrap_mean_test(
    returns: FloatArray,
    *,
    mean_block: float = 10.0,
    draws: int = 5000,
    seed: int = 0,
) -> dict[str, FloatArray | float]:
    """One-sided tests of ``mean > 0`` for every column, plus White's Reality Check.

    ``returns`` is ``[time, strategy]``. Columns share bootstrap paths so the
    cross-correlation between strategies is preserved. Per-strategy p-values use
    the centred bootstrap; the Reality Check p-value is for the best strategy
    after searching over all columns.
    """
    data = np.asarray(returns, dtype=np.float64)
    if data.ndim == 1:
        data = data[:, None]
    n = data.shape[0]
    rng = np.random.default_rng(seed)
    paths = stationary_bootstrap_indices(n, mean_block, draws, rng)
    means = data.mean(axis=0)
    boot = np.stack([data[path].mean(axis=0) for path in paths])
    centred = boot - means
    p_values = (centred >= means).mean(axis=0)
    stat = np.sqrt(n) * means.max()
    boot_max = np.sqrt(n) * centred.max(axis=1)
    return {
        "mean": means,
        "p_value": p_values,
        "reality_check_p": float((boot_max >= stat).mean()),
    }


def holm(p_values: FloatArray) -> FloatArray:
    """Holm-Bonferroni adjusted p-values (family-wise error control)."""
    p = np.asarray(p_values, dtype=np.float64)
    m = len(p)
    order = np.argsort(p)
    adjusted = np.empty(m)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (m - rank) * p[idx])
        adjusted[idx] = min(running, 1.0)
    return adjusted


def benjamini_hochberg(p_values: FloatArray) -> FloatArray:
    """Benjamini-Hochberg adjusted p-values (false discovery rate control)."""
    p = np.asarray(p_values, dtype=np.float64)
    m = len(p)
    order = np.argsort(p)
    adjusted = np.empty(m)
    running = 1.0
    for rank in range(m - 1, -1, -1):
        idx = order[rank]
        running = min(running, p[idx] * m / (rank + 1))
        adjusted[idx] = running
    return adjusted

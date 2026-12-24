"""Read-only CFD proxy. Axis order: day, decision minute, instrument, side."""

from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
CACHE = HERE.parents[2] / "session_entry" / "runs" / "evidence_panel.npz"
ASSETS = ("SPX", "NDX", "DJI")
FEE = 1.05


def load(until="2025-07-28"):
    with np.load(CACHE) as z:
        t = pd.to_datetime(z["ns"], utc=True).tz_convert("America/New_York")
        assert t.is_monotonic_increasing and t.is_unique
        minute = t.hour * 60 + t.minute - 570
        mask = (
            (t.year >= 2014)
            & (t < pd.Timestamp(until, tz=t.tz))
            & (t.weekday < 5)
            & (minute >= 0)
            & (minute < 390)
        )
        loc = np.flatnonzero(mask)
        days, starts, sizes = np.unique(
            t[mask].tz_localize(None).normalize(), return_index=True, return_counts=True
        )
        full = sizes == 390
        ix = loc[starts[full, None] + np.arange(390)]
        assert (minute.to_numpy()[ix] == np.arange(390)).all()
        arrays = [z[key][ix] for key in ("close", "high", "low", "spread")]
    good = np.logical_and.reduce([np.isfinite(a).all((1, 2)) & (a > 0).all((1, 2)) for a in arrays])
    print("days: any / complete / valid", len(days), len(ix), good.sum(), flush=True)
    return pd.DatetimeIndex(days[full][good]), *(a[good] for a in arrays)


def history(days, close, high, low):
    """HAR fitted on prior years. All predictors and barrier sizes lagged a day."""
    base = close[:, 0]
    up, down = high.max(1) / base - 1, 1 - low.min(1) / base
    width = np.maximum(1e4 * np.maximum(up, down), 1)
    risk = pd.DataFrame(width).rolling(20).median().shift().to_numpy()
    rv = 1e4 * np.linalg.norm(np.diff(np.log(close[:, ::5]), axis=1), axis=1)
    cols = [
        np.log(pd.DataFrame(np.maximum(a, 1)).rolling(n).mean().shift().to_numpy())
        for a in (1e4 * (up + down), rv)
        for n in (1, 5, 22)
    ]
    ids = np.broadcast_to(np.eye(len(ASSETS)), (*width.shape, len(ASSETS)))
    x = np.concatenate([np.stack(cols, -1), ids], -1)
    har = np.full_like(width, np.nan)
    for year in np.unique(days.year[days.year >= 2016]):
        fit = (days.year < year) & np.isfinite(x).all((1, 2))
        beta = np.linalg.lstsq(
            x[fit].reshape(-1, x.shape[-1]), np.log(width[fit]).ravel(), rcond=None
        )[0]
        har[days.year == year] = x[days.year == year] @ beta
    return risk, har


def features(close, high, low, spread, log_har):
    # No full-day normalization. Constants set units, not estimated on the sample.
    ret = np.diff(np.log(close), axis=1, prepend=np.log(close[:, :1])) * 1e4
    relative = (ret - ret.mean(2, keepdims=True)) * ret.shape[2] / (ret.shape[2] - 1)
    clock = np.arange(close.shape[1])[None, :, None] / 390
    x = np.stack(
        np.broadcast_arrays(
            ret / 5,
            relative / 3,
            np.log1p(spread * 1e4),
            np.log1p((high - low) / close * 1e4),
            clock,
            np.sin(2 * np.pi * clock),
            np.cos(2 * np.pi * clock),
            log_har[:, None] - 4.5,
        ),
        -1,
    )
    return np.clip(x, -8, 8).astype("float32")


def outcomes(close, high, low, spread, risk):
    """Input ends at forced exit. Do not count touches on the entry bar."""
    days, minutes, assets = close.shape
    n = minutes - 2
    gross = np.empty((days, n, assets, 2), dtype="float32")
    cost = np.empty(gross.shape[:-1], dtype="float32")
    future = np.arange(minutes)[None, :] >= np.arange(2, minutes)[:, None]
    for j in range(assets):
        for i in range(0, days, 32):
            b = slice(i, i + 32)
            px, d = close[b, 1:-1, j], risk[b, j, None]
            hi = (high[b, None, :, j] >= (px * (1 + d / 1e4))[..., None]) & future
            lo = (low[b, None, :, j] <= (px * (1 - d / 1e4))[..., None]) & future
            u = np.where(hi.any(2), hi.argmax(2), minutes)
            v = np.where(lo.any(2), lo.argmax(2), minutes)
            exit_at = np.minimum(u, v)
            last = exit_at == minutes
            change = 1e4 * (close[b, -1:, j] / px - 1)
            gross[b, :, j, 0] = np.where(last, change, np.where(u < v, d, -d))
            gross[b, :, j, 1] = np.where(last, -change, np.where(v < u, d, -d))
            out = np.take_along_axis(spread[b, :, j], exit_at.clip(max=minutes - 1), 1)
            cost[b, :, j] = 5e3 * (spread[b, 1:-1, j] + out) + FEE
    return gross - cost[..., None], cost


def prepare(until="2025-07-28"):
    days, close, high, low, spread = load(until)
    risk, har = history(days, close, high, low)
    use = days.year >= 2016
    bars = [a[use, :-1] for a in (close, high, low, spread)]
    x = features(*bars, har[use])[:, :-2].copy()
    net, cost = outcomes(*bars, risk[use])
    assert np.isfinite(x).all() and np.isfinite(net).all()
    return days[use], x, net.reshape(*net.shape[:2], -1), cost

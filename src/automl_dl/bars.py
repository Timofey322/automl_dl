"""Information-driven bars (López de Prado, AFML §2.3)."""

from __future__ import annotations

import numpy as np
import pandas as pd


def tick_rule(prices: np.ndarray | pd.Series, *, initial: int = 1) -> np.ndarray:
    """AFML tick rule.

    .. math::

        b_t =
        \\begin{cases}
        b_{t-1} & \\text{if } \\Delta p_t = 0 \\\\
        |\\Delta p_t| / \\Delta p_t & \\text{if } \\Delta p_t \\neq 0
        \\end{cases}
    """
    px = np.asarray(prices, dtype=float)
    if px.ndim != 1:
        raise ValueError("prices must be 1-D")
    if len(px) == 0:
        return np.array([], dtype=np.int8)
    if initial not in (-1, 1):
        raise ValueError("initial must be -1 or 1")

    signed = np.empty(len(px), dtype=float)
    signed[0] = float(initial)
    if len(px) > 1:
        signed[1:] = np.sign(px[1:] - px[:-1])
    signed[signed == 0.0] = np.nan
    # forward-fill zeros / first nan with previous signed tick
    mask = np.isnan(signed)
    idx = np.where(~mask, np.arange(len(signed)), 0)
    np.maximum.accumulate(idx, out=idx)
    filled = signed[idx]
    filled = np.where(np.isnan(filled), float(initial), filled)
    return filled.astype(np.int8)


def tick_imbalance_bars(
    trades: pd.DataFrame,
    *,
    price_col: str = "price",
    volume_col: str = "quantity",
    expected_ticks: float = 50.0,
    ew_window: int = 20,
    min_ticks: int = 10,
    max_ticks: int | None = None,
) -> pd.DataFrame:
    """Build Tick Imbalance Bars (AFML §2.3.2.1).

    Cumulative tick imbalance θ_T = Σ b_t. A bar closes when

        |θ_T| >= E_0[T] * |2 P[b_t = 1] - 1|

    with E_0[T] and P[b=1] updated by EWMA after each closed bar.
    """
    empty_cols = [
        "open",
        "high",
        "low",
        "close",
        "volume",
        "tick_count",
        "buy_ticks",
        "sell_ticks",
        "theta",
        "duration_s",
        "threshold",
        "e_t",
        "p_buy",
    ]
    if trades.empty:
        return pd.DataFrame(columns=empty_cols)

    required = {price_col, volume_col}
    missing = required.difference(trades.columns)
    if missing:
        raise ValueError(f"Missing trade columns: {sorted(missing)}")
    if expected_ticks <= 0:
        raise ValueError("expected_ticks must be > 0")
    if ew_window < 1:
        raise ValueError("ew_window must be >= 1")
    if min_ticks < 1:
        raise ValueError("min_ticks must be >= 1")

    frame = trades.sort_index()
    prices = frame[price_col].to_numpy(dtype=float)
    volumes = frame[volume_col].to_numpy(dtype=float)
    b = tick_rule(prices).astype(np.int32)
    n = len(prices)
    hard_cap = max_ticks if max_ticks is not None else max(int(expected_ticks * 20), min_ticks * 5)

    def _threshold(e_ticks: float, p: float) -> float:
        # AFML term vanishes when P≈0.5; floor by random-walk scale √E[T].
        return max(e_ticks * abs(2.0 * p - 1.0), float(np.sqrt(max(e_ticks, 1.0))), 1.0)

    alpha = 2.0 / (ew_window + 1.0)
    e_t = float(expected_ticks)
    p_buy = 0.5
    thresh = _threshold(e_t, p_buy)

    ends: list[int] = []
    metas: list[tuple[int, int, int, float, float, float]] = []
    # (tick_count, buy_ticks, theta, thresh, e_t, p_buy) at close

    start = 0
    theta = 0
    buy_ticks = 0
    for i in range(n):
        bi = int(b[i])
        theta += bi
        if bi > 0:
            buy_ticks += 1
        ticks_in_bar = i - start + 1
        if (abs(theta) >= thresh and ticks_in_bar >= min_ticks) or ticks_in_bar >= hard_cap:
            ends.append(i)
            metas.append((ticks_in_bar, buy_ticks, theta, thresh, e_t, p_buy))
            e_t = (1.0 - alpha) * e_t + alpha * ticks_in_bar
            p_buy = (1.0 - alpha) * p_buy + alpha * (buy_ticks / ticks_in_bar)
            thresh = _threshold(e_t, p_buy)
            start = i + 1
            theta = 0
            buy_ticks = 0

    if not ends:
        return pd.DataFrame(columns=empty_cols)

    rows: list[dict[str, object]] = []
    start = 0
    for end, (tc, bt, th, thr, et, pb) in zip(ends, metas, strict=True):
        sl = slice(start, end + 1)
        px = prices[sl]
        vol = volumes[sl]
        t0 = frame.index[start]
        t1 = frame.index[end]
        rows.append(
            {
                "open": float(px[0]),
                "high": float(px.max()),
                "low": float(px.min()),
                "close": float(px[-1]),
                "volume": float(vol.sum()),
                "tick_count": int(tc),
                "buy_ticks": int(bt),
                "sell_ticks": int(tc - bt),
                "theta": int(th),
                "duration_s": float((t1 - t0).total_seconds()),
                "threshold": float(thr),
                "e_t": float(et),
                "p_buy": float(pb),
            }
        )
        start = end + 1

    out = pd.DataFrame(rows)
    out.index = pd.DatetimeIndex([frame.index[e] for e in ends], name="bar_end")
    return out


def dollar_bars(
    candles: pd.DataFrame,
    notional: pd.Series,
    *,
    threshold: float,
) -> pd.DataFrame:
    """Aggregate minute candles into bars of roughly equal traded notional.

    A bar closes on the minute that pushes cumulative notional to ``threshold``.
    The timestamp is the close of that minute, so the bar is known only then.
    """
    if threshold <= 0:
        raise ValueError("threshold must be > 0")
    required = {"open", "high", "low", "close", "volume"}
    missing = required.difference(candles.columns)
    if missing:
        raise ValueError(f"Missing OHLCV columns: {sorted(missing)}")

    frame = candles.sort_index()
    dollars = notional.reindex(frame.index).fillna(0.0).to_numpy(dtype=float)
    if len(frame) == 0:
        return pd.DataFrame(
            columns=["open", "high", "low", "close", "volume", "notional", "n_minutes"]
        )

    opens = frame["open"].to_numpy(dtype=float)
    highs = frame["high"].to_numpy(dtype=float)
    lows = frame["low"].to_numpy(dtype=float)
    closes = frame["close"].to_numpy(dtype=float)
    volumes = frame["volume"].to_numpy(dtype=float)

    rows: list[dict[str, float]] = []
    ends: list[pd.Timestamp] = []
    start = 0
    acc = 0.0
    for i, amount in enumerate(dollars):
        acc += float(amount)
        if acc >= threshold:
            sl = slice(start, i + 1)
            rows.append(
                {
                    "open": float(opens[start]),
                    "high": float(np.max(highs[sl])),
                    "low": float(np.min(lows[sl])),
                    "close": float(closes[i]),
                    "volume": float(np.sum(volumes[sl])),
                    "notional": float(acc),
                    "n_minutes": float(i - start + 1),
                }
            )
            ends.append(frame.index[i])
            start = i + 1
            acc = 0.0

    out = pd.DataFrame(rows)
    out.index = pd.DatetimeIndex(ends, name="bar_end")
    return out

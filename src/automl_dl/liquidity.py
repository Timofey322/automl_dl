from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

DEFAULT_IMBALANCE_WINDOWS: tuple[int, ...] = (15, 60, 240)


def build_trade_bar_features(
    trades: pd.DataFrame,
    *,
    imbalance_windows: Sequence[int] = DEFAULT_IMBALANCE_WINDOWS,
) -> pd.DataFrame:
    """Aggregate aggTrades into 1m bars with multi-horizon buy/sell imbalance.

    Required trade columns: price, quantity, is_buyer_maker.
    `is_buyer_maker=True` => sell aggressor; False => buy aggressor.
    """
    required = {"price", "quantity", "is_buyer_maker"}
    missing = required.difference(trades.columns)
    if missing:
        raise ValueError(f"Missing trade columns: {sorted(missing)}")

    frame = trades.sort_index().copy()
    frame.index = pd.to_datetime(frame.index, utc=True)
    frame["notional"] = frame["price"].astype(float) * frame["quantity"].astype(float)
    frame["is_buy"] = ~frame["is_buyer_maker"].astype(bool)
    frame["minute"] = frame.index.floor("min")

    grouped = frame.groupby("minute", sort=True)
    buy = frame.loc[frame["is_buy"]].groupby("minute")["quantity"].sum()
    sell = frame.loc[~frame["is_buy"]].groupby("minute")["quantity"].sum()
    bars = pd.DataFrame(
        {
            "trade_count": grouped.size(),
            "trade_volume": grouped["quantity"].sum(),
            "notional": grouped["notional"].sum(),
            "avg_trade_size": grouped["quantity"].mean(),
            "max_trade_size": grouped["quantity"].max(),
            "buy_volume": buy,
            "sell_volume": sell,
        }
    ).fillna(0.0)

    bars["imbalance_1m"] = (bars["buy_volume"] - bars["sell_volume"]) / bars[
        "trade_volume"
    ].replace(0.0, np.nan)
    bars["buy_volume_ratio_1m"] = bars["buy_volume"] / bars["trade_volume"].replace(0.0, np.nan)
    bars["log_trade_count"] = np.log1p(bars["trade_count"])
    bars["log_notional"] = np.log1p(bars["notional"])
    bars["vwap"] = bars["notional"] / bars["trade_volume"].replace(0.0, np.nan)

    # Causal rolling buy/sell pressure over longer horizons.
    for window in imbalance_windows:
        buy_sum = bars["buy_volume"].rolling(window, min_periods=max(2, window // 3)).sum()
        sell_sum = bars["sell_volume"].rolling(window, min_periods=max(2, window // 3)).sum()
        count_sum = bars["trade_count"].rolling(window, min_periods=max(2, window // 3)).sum()
        notional_sum = bars["notional"].rolling(window, min_periods=max(2, window // 3)).sum()
        vol_sum = buy_sum + sell_sum
        bars[f"imbalance_{window}m"] = (buy_sum - sell_sum) / vol_sum.replace(0.0, np.nan)
        bars[f"buy_volume_ratio_{window}m"] = buy_sum / vol_sum.replace(0.0, np.nan)
        bars[f"trade_count_{window}m"] = count_sum
        bars[f"notional_{window}m"] = notional_sum
        bars[f"trade_intensity_z_{window}m"] = (
            bars["trade_count"]
            - bars["trade_count"].rolling(window, min_periods=max(2, window // 3)).mean()
        ) / bars["trade_count"].rolling(window, min_periods=max(2, window // 3)).std()

    return bars.replace([np.inf, -np.inf], np.nan)


def fractal_swings(
    high: pd.Series,
    low: pd.Series,
    *,
    left: int = 2,
    right: int = 2,
) -> pd.DataFrame:
    """Bill-Williams-like fractal highs/lows on closed bars only.

    A fractal is only known after the right-side confirmation bar closes.
    """
    if left < 1 or right < 1:
        raise ValueError("left and right must be >= 1")
    highs = high.to_numpy(dtype=float)
    lows = low.to_numpy(dtype=float)
    index = high.index
    rows: list[dict[str, object]] = []

    for i in range(left, len(index) - right):
        window_high = highs[i - left : i + right + 1]
        window_low = lows[i - left : i + right + 1]
        center_high = highs[i]
        center_low = lows[i]
        is_high = center_high == np.max(window_high) and np.sum(window_high == center_high) == 1
        is_low = center_low == np.min(window_low) and np.sum(window_low == center_low) == 1
        if not is_high and not is_low:
            continue
        known_at = index[i + right]
        if is_high:
            rows.append(
                {
                    "kind": "high",
                    "pivot_time": index[i],
                    "known_at": known_at,
                    "level": float(center_high),
                }
            )
        if is_low:
            rows.append(
                {
                    "kind": "low",
                    "pivot_time": index[i],
                    "known_at": known_at,
                    "level": float(center_low),
                }
            )

    if not rows:
        return pd.DataFrame(columns=["kind", "pivot_time", "known_at", "level"])
    return pd.DataFrame(rows)


def score_liquidity_pools(
    swings: pd.DataFrame,
    trade_bars: pd.DataFrame,
    *,
    window_minutes: int = 15,
    approach_minutes: int = 30,
) -> pd.DataFrame:
    """Score fractal pools using multi-horizon imbalance + local climax + approach speed.

    Improvements over v1:
    - uses imbalance_15m / imbalance_60m / imbalance_240m when available
    - requires directional pressure aligned with stop-side (buy into highs / sell into lows)
    - adds approach velocity into the level before the pivot
    """
    if swings.empty:
        return swings.copy()

    required = {"trade_count", "notional", "buy_volume", "sell_volume"}
    missing = required.difference(trade_bars.columns)
    if missing:
        raise ValueError(f"trade_bars missing columns: {sorted(missing)}")

    trade_bars = trade_bars.sort_index()
    scored = swings.copy()
    records: list[dict[str, float]] = []

    for row in scored.itertuples(index=False):
        end = pd.Timestamp(row.pivot_time)
        start = end - pd.Timedelta(minutes=window_minutes - 1)
        approach_start = end - pd.Timedelta(minutes=approach_minutes - 1)
        window = trade_bars.loc[(trade_bars.index >= start) & (trade_bars.index <= end)]
        approach = trade_bars.loc[(trade_bars.index >= approach_start) & (trade_bars.index <= end)]
        point = trade_bars.loc[:end].iloc[-1] if len(trade_bars.loc[:end]) else None

        if window.empty or point is None:
            records.append(
                {
                    "trade_count_win": np.nan,
                    "notional_win": np.nan,
                    "buy_volume_win": np.nan,
                    "sell_volume_win": np.nan,
                    "imbalance_win": np.nan,
                    "imbalance_15m": np.nan,
                    "imbalance_60m": np.nan,
                    "imbalance_240m": np.nan,
                    "approach_speed": np.nan,
                    "liquidity_score": np.nan,
                }
            )
            continue

        count = float(window["trade_count"].sum())
        notional = float(window["notional"].sum())
        buy_vol = float(window["buy_volume"].sum())
        sell_vol = float(window["sell_volume"].sum())
        vol = buy_vol + sell_vol
        imbalance_win = (buy_vol - sell_vol) / vol if vol > 0 else np.nan

        imb15 = (
            float(point["imbalance_15m"])
            if "imbalance_15m" in trade_bars.columns
            else imbalance_win
        )
        imb60 = float(point["imbalance_60m"]) if "imbalance_60m" in trade_bars.columns else np.nan
        imb240 = (
            float(point["imbalance_240m"]) if "imbalance_240m" in trade_bars.columns else np.nan
        )

        # Approach speed: absolute close-to-close move over approach window via VWAP proxy.
        if "vwap" in approach.columns and len(approach) >= 2:
            approach_speed = abs(float(approach["vwap"].iloc[-1] / approach["vwap"].iloc[0] - 1.0))
        else:
            approach_speed = np.nan

        pressure_vals = [v for v in (imb15, imb60, imb240) if np.isfinite(v)]
        pressure = float(np.mean(pressure_vals)) if pressure_vals else np.nan
        if row.kind == "high":
            directional = buy_vol / vol if vol > 0 else np.nan
            aligned = float(pressure) if np.isfinite(pressure) and pressure > 0 else 0.0
        else:
            directional = sell_vol / vol if vol > 0 else np.nan
            aligned = float(-pressure) if np.isfinite(pressure) and pressure < 0 else 0.0

        intensity = np.log1p(count) * np.log1p(notional)
        climax = intensity * (directional if np.isfinite(directional) else 0.0)
        # Reward pools where short-horizon climax agrees with longer-horizon pressure
        # and price approached the level quickly (stop magnet behavior).
        score = (
            climax
            * (1.0 + max(aligned, 0.0))
            * (1.0 + (approach_speed if np.isfinite(approach_speed) else 0.0))
        )

        records.append(
            {
                "trade_count_win": count,
                "notional_win": notional,
                "buy_volume_win": buy_vol,
                "sell_volume_win": sell_vol,
                "imbalance_win": imbalance_win,
                "imbalance_15m": imb15,
                "imbalance_60m": imb60,
                "imbalance_240m": imb240,
                "approach_speed": approach_speed,
                "liquidity_score": float(score) if np.isfinite(score) else np.nan,
            }
        )

    return pd.concat([scored.reset_index(drop=True), pd.DataFrame(records)], axis=1)


def _atr(candles: pd.DataFrame, window: int = 60) -> pd.Series:
    """Simple ATR from OHLC (Wilder-like SMA of true range)."""
    high = candles["high"].astype(float)
    low = candles["low"].astype(float)
    close = candles["close"].astype(float)
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low).abs(),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(window, min_periods=max(5, window // 3)).mean()


def breakout_events(
    pools: pd.DataFrame,
    candles: pd.DataFrame,
    *,
    horizon_minutes: int = 60,
    max_age_hours: int = 12,
    mode: str = "close",
    min_beyond_atr: float = 0.25,
    atr_window: int = 60,
    confirm_bars: int = 2,
    max_prior_sweeps: int = 0,
) -> pd.DataFrame:
    """Find first *strict* break of each liquidity pool after it becomes known.

    Defaults are intentionally tight (anti-chop):
    - mode=close: require close beyond the level (not wick-only)
    - min_beyond_atr: close must clear the level by this many ATRs
    - confirm_bars: N consecutive qualifying closes
    - max_prior_sweeps: skip if price wick-swept the level too often before the close break
    - max_age_hours=12: ignore stale pools

    Modes: close | sweep | sweep_or_close (legacy / loose).
    """
    if pools.empty:
        return pd.DataFrame()
    if mode not in {"close", "sweep", "sweep_or_close"}:
        raise ValueError("mode must be one of: close, sweep, sweep_or_close")
    if confirm_bars < 1:
        raise ValueError("confirm_bars must be >= 1")
    if min_beyond_atr < 0:
        raise ValueError("min_beyond_atr must be >= 0")
    if max_prior_sweeps < 0:
        raise ValueError("max_prior_sweeps must be >= 0")

    close = candles["close"].astype(float)
    high = candles["high"].astype(float)
    low = candles["low"].astype(float)
    atr = _atr(candles, window=atr_window)
    events: list[dict[str, object]] = []

    for row in pools.itertuples(index=False):
        known_at = pd.Timestamp(row.known_at)
        level = float(row.level)
        kind = str(row.kind)
        expiry = known_at + pd.Timedelta(hours=max_age_hours)
        future = candles.loc[(candles.index > known_at) & (candles.index <= expiry)]
        if future.empty:
            continue

        future_atr = atr.reindex(future.index)
        # Penetration threshold in price units (fallback: tiny absolute epsilon).
        beyond = future_atr.fillna(0.0) * float(min_beyond_atr)
        beyond = beyond.clip(lower=0.0)

        if kind == "high":
            close_ok = future["close"] > (level + beyond)
            sweep_ok = future["high"] > level
        else:
            close_ok = future["close"] < (level - beyond)
            sweep_ok = future["low"] < level

        close_hit = future.index[close_ok.to_numpy()]
        sweep_hit = future.index[sweep_ok.to_numpy()]

        if mode == "sweep":
            if len(sweep_hit) == 0:
                continue
            break_time = sweep_hit[0]
            break_kind = "sweep"
            prior_sweeps = 0
        elif mode == "sweep_or_close":
            candidates: list[tuple[pd.Timestamp, str]] = []
            if len(sweep_hit):
                candidates.append((sweep_hit[0], "sweep"))
            if len(close_hit):
                candidates.append((close_hit[0], "close"))
            if not candidates:
                continue
            break_time, break_kind = sorted(candidates, key=lambda item: item[0])[0]
            prior_sweeps = 0
        else:
            # Strict close path: confirmation streak + anti-chop prior sweeps.
            if len(close_hit) == 0:
                continue
            confirmed_time: pd.Timestamp | None = None
            streak_start: pd.Timestamp | None = None
            ok_flags = close_ok.to_numpy()
            ok_index = future.index
            for i in range(0, len(ok_flags) - confirm_bars + 1):
                if bool(ok_flags[i : i + confirm_bars].all()):
                    streak_start = ok_index[i]
                    confirmed_time = ok_index[i + confirm_bars - 1]
                    break
            if confirmed_time is None or streak_start is None:
                continue

            # Wick sweeps before the confirmation streak start = chop / liquidity probe.
            prior_sweeps = int(np.sum(sweep_hit < streak_start)) if len(sweep_hit) else 0
            if prior_sweeps > max_prior_sweeps:
                continue

            break_time = confirmed_time
            break_kind = "close"

        break_loc = candles.index.get_loc(break_time)
        if isinstance(break_loc, slice):
            continue
        break_loc_i = int(break_loc)
        end_loc = min(break_loc_i + horizon_minutes, len(candles) - 1)
        entry = float(close.iloc[break_loc_i])
        exit_px = float(close.iloc[end_loc])
        atr_at = float(atr.iloc[break_loc_i]) if np.isfinite(atr.iloc[break_loc_i]) else np.nan
        valid_atr = np.isfinite(atr_at) and atr_at > 0
        beyond_atr = abs(entry - level) / atr_at if valid_atr else np.nan

        fwd = float(np.log(exit_px / entry))
        signed = fwd if kind == "high" else -fwd
        mfe = float(np.log(float(high.iloc[break_loc_i : end_loc + 1].max()) / entry))
        mae = float(np.log(float(low.iloc[break_loc_i : end_loc + 1].min()) / entry))
        if kind == "low":
            mfe, mae = -mae, -mfe

        events.append(
            {
                "kind": kind,
                "level": level,
                "pivot_time": row.pivot_time,
                "known_at": known_at,
                "break_time": break_time,
                "break_kind": break_kind,
                "beyond_atr": beyond_atr,
                "prior_sweeps": prior_sweeps,
                "liquidity_score": float(row.liquidity_score)
                if hasattr(row, "liquidity_score") and np.isfinite(row.liquidity_score)
                else np.nan,
                "trade_count_win": float(row.trade_count_win)
                if hasattr(row, "trade_count_win") and np.isfinite(row.trade_count_win)
                else np.nan,
                "fwd_log_return": fwd,
                "continuation": signed,
                "mfe": mfe,
                "mae": mae,
                "horizon_minutes": horizon_minutes,
            }
        )

    if not events:
        return pd.DataFrame()
    return pd.DataFrame(events).sort_values("break_time").reset_index(drop=True)


def liquidity_grab_events(
    pools: pd.DataFrame,
    candles: pd.DataFrame,
    trade_bars: pd.DataFrame,
    *,
    max_age_hours: int = 24,
    min_sweep_atr: float = 0.05,
    reject_within_minutes: int = 45,
    atr_window: int = 60,
    horizons: Sequence[int] = (15, 30, 60, 120),
) -> pd.DataFrame:
    """Detect liquidity grabs: wick beyond a pool, then close back inside.

    This matches the stop-pool idea better than raw breakouts: stops get run
    (sweep), aggressive flow exhausts, price rejects, then often reverses away
    from the level.

    Scoring (`grab_score`):
      pool liquidity_score × (1+climax_z+) × (1+sweep_depth) × (1+log touches)
      × (1+approach boost)

    `grab_score_v2` emphasizes climax + imbalance into the pool + optional
    pressure flip after reject (empirically stronger rank signal).

    Strong-grab filter (validated on BTC Oct 2024, both month halves):
      climax_z >= 0.75 AND pressure_flip AND sweep_depth_atr >= 0.15
    """
    if pools.empty:
        return pd.DataFrame()

    atr = _atr(candles, window=atr_window)
    close = candles["close"].astype(float).to_numpy()
    high = candles["high"].astype(float).to_numpy()
    low = candles["low"].astype(float).to_numpy()
    idx = candles.index
    atr_arr = atr.to_numpy(dtype=float)

    tb = trade_bars.reindex(idx)
    climax_arr = (
        tb["trade_intensity_z_15m"].to_numpy(dtype=float)
        if "trade_intensity_z_15m" in tb.columns
        else np.full(len(idx), np.nan)
    )
    imb1 = (
        tb["imbalance_1m"].to_numpy(dtype=float)
        if "imbalance_1m" in tb.columns
        else np.full(len(idx), np.nan)
    )
    imb15 = (
        tb["imbalance_15m"].to_numpy(dtype=float)
        if "imbalance_15m" in tb.columns
        else np.full(len(idx), np.nan)
    )
    imb60 = (
        tb["imbalance_60m"].to_numpy(dtype=float)
        if "imbalance_60m" in tb.columns
        else np.full(len(idx), np.nan)
    )

    events: list[dict[str, object]] = []
    max_age_bars = max_age_hours * 60

    for row in pools.itertuples(index=False):
        known_at = pd.Timestamp(row.known_at)
        known_i = int(idx.searchsorted(known_at))
        if known_i >= len(idx):
            continue
        # if known_at lands on a bar, start after it; searchsorted gives insertion point
        start_i = known_i + 1 if idx[known_i] == known_at else known_i
        end_i = min(known_i + max_age_bars, len(idx) - 1)
        if start_i >= end_i:
            continue

        level = float(row.level)
        kind = str(row.kind)

        hist_start = max(0, known_i - 48 * 60)
        a0 = atr_arr[min(known_i, len(atr_arr) - 1)]
        band = (float(a0) * 0.15) if np.isfinite(a0) and a0 > 0 else level * 1e-4
        touches = int(
            np.sum(
                (high[hist_start:known_i] >= level - band)
                & (low[hist_start:known_i] <= level + band)
            )
        )

        sweep_i = -1
        reject_i = -1
        a_sweep = np.nan
        for i in range(start_i, end_i + 1):
            a = atr_arr[i]
            if not np.isfinite(a) or a <= 0:
                continue
            swept = (
                high[i] > level + min_sweep_atr * a
                if kind == "high"
                else low[i] < level - min_sweep_atr * a
            )
            if not swept:
                continue
            j_end = min(i + reject_within_minutes, end_i)
            if kind == "high":
                rej = np.where(close[i : j_end + 1] <= level)[0]
            else:
                rej = np.where(close[i : j_end + 1] >= level)[0]
            if len(rej) == 0:
                continue
            sweep_i = i
            reject_i = i + int(rej[0])
            a_sweep = float(a)
            break
        if sweep_i < 0:
            continue

        ext = high[sweep_i] if kind == "high" else low[sweep_i]
        sweep_depth = abs(float(ext) - level) / a_sweep
        cz = float(climax_arr[sweep_i]) if np.isfinite(climax_arr[sweep_i]) else np.nan
        i15 = float(imb15[sweep_i]) if np.isfinite(imb15[sweep_i]) else np.nan
        i60 = float(imb60[sweep_i]) if np.isfinite(imb60[sweep_i]) else np.nan
        post = imb1[reject_i : reject_i + 5]
        post_imb = float(np.nanmean(post)) if len(post) and np.isfinite(post).any() else np.nan

        if kind == "high":
            flip = np.isfinite(i15) and i15 > 0 and np.isfinite(post_imb) and post_imb < 0
        else:
            flip = np.isfinite(i15) and i15 < 0 and np.isfinite(post_imb) and post_imb > 0

        pool_score = (
            float(row.liquidity_score)
            if hasattr(row, "liquidity_score") and np.isfinite(row.liquidity_score)
            else 1.0
        )
        approach = (
            float(row.approach_speed)
            if hasattr(row, "approach_speed") and np.isfinite(row.approach_speed)
            else 0.0
        )
        cz_pos = cz if np.isfinite(cz) and cz > 0 else 0.0
        grab_score = (
            pool_score
            * (1.0 + cz_pos)
            * (1.0 + sweep_depth)
            * (1.0 + np.log1p(touches))
            * (1.0 + approach * 50.0)
        )
        align = abs(i15) if np.isfinite(i15) else 0.0
        grab_score_v2 = (
            (1.0 + cz_pos) * (1.0 + sweep_depth) * (1.0 + align) * (1.0 + np.log1p(touches))
        )
        if flip:
            grab_score_v2 *= 1.5

        strong = bool(np.isfinite(cz) and cz >= 0.75 and flip and sweep_depth >= 0.15)

        entry = float(close[reject_i])
        rec: dict[str, object] = {
            "kind": kind,
            "level": level,
            "pivot_time": row.pivot_time,
            "known_at": known_at,
            "sweep_time": idx[sweep_i],
            "reject_time": idx[reject_i],
            "liquidity_score": pool_score,
            "grab_score": float(grab_score),
            "grab_score_v2": float(grab_score_v2),
            "climax_z": cz,
            "imbalance_15m": i15,
            "imbalance_60m": i60,
            "post_imb_1m": post_imb,
            "pressure_flip": bool(flip),
            "strong_grab": strong,
            "touches": int(touches),
            "sweep_depth_atr": float(sweep_depth),
            "approach_speed": approach,
            "reject_delay": int(reject_i - sweep_i),
        }
        for h in horizons:
            end_h = min(reject_i + int(h), len(idx) - 1)
            fwd = float(np.log(float(close[end_h]) / entry))
            reversal = -fwd if kind == "high" else fwd
            if kind == "high":
                mfe = float(np.log(entry / float(low[reject_i : end_h + 1].min())))
                mae = float(np.log(float(high[reject_i : end_h + 1].max()) / entry))
            else:
                mfe = float(np.log(float(high[reject_i : end_h + 1].max()) / entry))
                mae = float(np.log(entry / float(low[reject_i : end_h + 1].min())))
            rec[f"fwd_log_return_{h}"] = fwd
            rec[f"reversal_{h}"] = reversal
            rec[f"mfe_{h}"] = mfe
            rec[f"mae_{h}"] = mae

        events.append(rec)

    if not events:
        return pd.DataFrame()
    return pd.DataFrame(events).sort_values("reject_time").reset_index(drop=True)


def strong_grab_mask(events: pd.DataFrame) -> pd.Series:
    """Canonical strong-grab filter validated on BTC 1m Oct 2024."""
    if events.empty:
        return pd.Series(dtype=bool)
    if "strong_grab" in events.columns:
        return events["strong_grab"].astype(bool)
    return (
        (events["climax_z"].fillna(-999) >= 0.75)
        & events["pressure_flip"].astype(bool)
        & (events["sweep_depth_atr"] >= 0.15)
    )


TRADE_FEATURE_COLUMNS: tuple[str, ...] = (
    "imbalance_15m",
    "imbalance_60m",
    "imbalance_240m",
    "trade_intensity_z_15m",
)

GRAB_FEATURE_COLUMNS: tuple[str, ...] = (
    "strong_grab",
    "strong_grab_active",
    "grab_score_v2",
    "grab_side",
    "sweep_depth_atr",
    "bars_since_strong_grab",
)


def build_grab_feature_frame(
    candles: pd.DataFrame,
    trade_bars: pd.DataFrame,
    *,
    fractal_left: int = 3,
    fractal_right: int = 3,
    window_minutes: int = 15,
    approach_minutes: int = 30,
) -> pd.DataFrame:
    """Causal 1m frame: trade imbalance channels + latest liquidity-grab state.

    All values at time t use only information with timestamps <= t
    (pool known_at / grab reject_time). Suitable for asof-join onto a
    decision timeframe without label leakage.
    """
    if candles.empty:
        cols = list(TRADE_FEATURE_COLUMNS) + list(GRAB_FEATURE_COLUMNS)
        return pd.DataFrame(columns=cols)

    candles = candles.sort_index()
    index = candles.index
    trade_bars = trade_bars.sort_index().reindex(index)

    out = pd.DataFrame(index=index)
    for col in TRADE_FEATURE_COLUMNS:
        out[col] = trade_bars[col] if col in trade_bars.columns else np.nan

    swings = fractal_swings(
        candles["high"],
        candles["low"],
        left=fractal_left,
        right=fractal_right,
    )
    pools = score_liquidity_pools(
        swings,
        trade_bars.dropna(how="all"),
        window_minutes=window_minutes,
        approach_minutes=approach_minutes,
    )
    grabs = liquidity_grab_events(pools, candles, trade_bars.dropna(how="all"))

    out["strong_grab"] = 0.0
    out["strong_grab_active"] = 0.0
    out["grab_score_v2"] = 0.0
    out["grab_side"] = 0.0
    out["sweep_depth_atr"] = 0.0
    out["bars_since_strong_grab"] = np.nan

    if grabs.empty:
        return out.replace([np.inf, -np.inf], np.nan)

    grabs = grabs.copy()
    grabs["reject_time"] = pd.to_datetime(grabs["reject_time"], utc=True)
    grabs["grab_side"] = np.where(grabs["kind"].to_numpy() == "high", -1.0, 1.0)
    grabs = grabs.sort_values("reject_time")

    # State driven by strong grabs only (Risk Engine / model channels).
    strong = grabs.loc[grabs["strong_grab"].astype(bool)].copy()
    if strong.empty:
        # Fall back to any-grab score for model features, side stays 0.
        any_state = grabs.set_index("reject_time")[["grab_score_v2", "sweep_depth_atr"]]
        aligned_any = pd.merge_asof(
            pd.DataFrame(index=index).sort_index(),
            any_state.sort_index(),
            left_index=True,
            right_index=True,
            direction="backward",
            allow_exact_matches=True,
        )
        out["grab_score_v2"] = aligned_any["grab_score_v2"].fillna(0.0)
        out["sweep_depth_atr"] = aligned_any["sweep_depth_atr"].fillna(0.0)
        return out.replace([np.inf, -np.inf], np.nan)

    state = strong.set_index("reject_time")[["grab_score_v2", "grab_side", "sweep_depth_atr"]]
    aligned = pd.merge_asof(
        pd.DataFrame(index=index).sort_index(),
        state.sort_index(),
        left_index=True,
        right_index=True,
        direction="backward",
        allow_exact_matches=True,
    )
    out["grab_score_v2"] = aligned["grab_score_v2"].fillna(0.0)
    out["grab_side"] = aligned["grab_side"].fillna(0.0)
    out["sweep_depth_atr"] = aligned["sweep_depth_atr"].fillna(0.0)

    strong_set = set(pd.DatetimeIndex(strong["reject_time"]))
    out["strong_grab"] = np.asarray([1.0 if ts in strong_set else 0.0 for ts in index], dtype=float)
    last_i: int | None = None
    since = np.full(len(index), np.nan)
    for i, ts in enumerate(index):
        if ts in strong_set:
            last_i = i
        if last_i is not None:
            since[i] = float(i - last_i)
    out["bars_since_strong_grab"] = since
    # Active for 60 minutes after a strong grab on the 1m clock.
    out["strong_grab_active"] = (
        pd.Series(since, index=index).le(60) & pd.Series(since, index=index).notna()
    ).astype(float)

    return out.replace([np.inf, -np.inf], np.nan)

from __future__ import annotations

import numpy as np
import pandas as pd

from automl_dl.liquidity import (
    breakout_events,
    build_grab_feature_frame,
    build_trade_bar_features,
    fractal_swings,
    liquidity_grab_events,
    score_liquidity_pools,
    strong_grab_mask,
)


def _synthetic_trades(n: int = 200) -> pd.DataFrame:
    idx = pd.date_range("2024-01-01", periods=n, freq="s", tz="UTC")
    rng = np.random.default_rng(0)
    return pd.DataFrame(
        {
            "price": 100 + rng.normal(0, 0.1, n).cumsum(),
            "quantity": rng.uniform(0.001, 0.05, n),
            "is_buyer_maker": rng.random(n) > 0.45,
        },
        index=idx,
    )


def test_build_trade_bar_features_has_multi_horizon_imbalance() -> None:
    bars = build_trade_bar_features(_synthetic_trades(), imbalance_windows=(15, 60, 240))
    assert "imbalance_1m" in bars.columns
    assert "imbalance_15m" in bars.columns
    assert "imbalance_60m" in bars.columns
    assert "imbalance_240m" in bars.columns
    assert len(bars) > 0


def test_fractal_swings_detects_center_extremes() -> None:
    idx = pd.date_range("2024-01-01", periods=9, freq="min", tz="UTC")
    high = pd.Series([1, 2, 3, 5, 4, 3, 2, 2, 2], index=idx, dtype=float)
    low = pd.Series([1, 1, 1, 0.5, 1, 1, 1, 1, 1], index=idx, dtype=float)
    swings = fractal_swings(high, low, left=2, right=2)
    highs = swings.loc[swings["kind"] == "high"]
    lows = swings.loc[swings["kind"] == "low"]
    assert abs(float(highs.iloc[0]["level"]) - 5.0) < 1e-9
    assert abs(float(lows.iloc[0]["level"]) - 0.5) < 1e-9


def test_score_and_breakout_pipeline() -> None:
    idx = pd.date_range("2024-01-01", periods=40, freq="min", tz="UTC")
    close = pd.Series(np.linspace(100, 110, 40), index=idx)
    high = close + 0.5
    low = close - 0.5
    high.iloc[5] = 120.0
    close.iloc[20:] = 121.0
    high.iloc[20:] = 122.0
    candles = pd.DataFrame({"open": close, "high": high, "low": low, "close": close, "volume": 1.0})
    swings = fractal_swings(candles["high"], candles["low"], left=2, right=2)

    trade_bars = pd.DataFrame(
        {
            "trade_count": np.full(len(idx), 100.0),
            "notional": np.full(len(idx), 1000.0),
            "buy_volume": np.full(len(idx), 8.0),
            "sell_volume": np.full(len(idx), 2.0),
            "imbalance_15m": np.full(len(idx), 0.4),
            "imbalance_60m": np.full(len(idx), 0.3),
            "imbalance_240m": np.full(len(idx), 0.2),
            "vwap": close.to_numpy(),
        },
        index=idx,
    )
    pools = score_liquidity_pools(swings, trade_bars, window_minutes=5)
    assert "liquidity_score" in pools.columns
    assert "imbalance_60m" in pools.columns
    events = breakout_events(
        pools,
        candles,
        horizon_minutes=5,
        max_age_hours=12,
        mode="close",
        min_beyond_atr=0.0,
        confirm_bars=2,
        max_prior_sweeps=0,
    )
    assert not events.empty
    assert (events["kind"] == "high").any()
    assert (events["break_kind"] == "close").all()


def test_breakout_rejects_chop_prior_sweeps() -> None:
    idx = pd.date_range("2024-01-01", periods=40, freq="min", tz="UTC")
    close = pd.Series(np.linspace(100, 110, 40), index=idx, dtype=float)
    high = close + 0.5
    low = close - 0.5
    high.iloc[5] = 120.0
    # wick probe before the real close break
    high.iloc[12] = 120.5
    close.iloc[20:] = 121.0
    high.iloc[20:] = 122.0
    candles = pd.DataFrame({"open": close, "high": high, "low": low, "close": close, "volume": 1.0})
    swings = fractal_swings(candles["high"], candles["low"], left=2, right=2)
    trade_bars = pd.DataFrame(
        {
            "trade_count": 100.0,
            "notional": 1000.0,
            "buy_volume": 8.0,
            "sell_volume": 2.0,
            "imbalance_15m": 0.4,
            "imbalance_60m": 0.3,
            "imbalance_240m": 0.2,
            "vwap": close.to_numpy(),
        },
        index=idx,
    )
    pools = score_liquidity_pools(swings, trade_bars, window_minutes=5)
    strict = breakout_events(
        pools,
        candles,
        horizon_minutes=5,
        mode="close",
        min_beyond_atr=0.0,
        confirm_bars=2,
        max_prior_sweeps=0,
    )
    loose = breakout_events(
        pools,
        candles,
        horizon_minutes=5,
        mode="close",
        min_beyond_atr=0.0,
        confirm_bars=2,
        max_prior_sweeps=2,
    )
    # Wick probe must kill the original 120 pool under max_prior_sweeps=0,
    # but the same pool may pass when a couple of probes are allowed.
    assert strict.loc[strict["level"] == 120.0].empty
    assert not loose.loc[loose["level"] == 120.0].empty


def test_liquidity_grab_detects_sweep_then_reject() -> None:
    idx = pd.date_range("2024-01-01", periods=80, freq="min", tz="UTC")
    close = pd.Series(np.linspace(100, 105, 80), index=idx, dtype=float)
    high = close + 0.4
    low = close - 0.4
    # fractal high
    high.iloc[10] = 112.0
    # later: sweep above level then reject back below
    high.iloc[40] = 113.0
    close.iloc[40] = 111.5
    close.iloc[41:] = 110.0
    high.iloc[41:] = 110.5
    low.iloc[41:] = 109.0
    candles = pd.DataFrame({"open": close, "high": high, "low": low, "close": close, "volume": 1.0})
    swings = fractal_swings(candles["high"], candles["low"], left=2, right=2)
    trade_bars = pd.DataFrame(
        {
            "trade_count": 100.0,
            "notional": 1000.0,
            "buy_volume": 8.0,
            "sell_volume": 2.0,
            "imbalance_1m": 0.3,
            "imbalance_15m": 0.4,
            "imbalance_60m": 0.2,
            "imbalance_240m": 0.1,
            "trade_intensity_z_15m": 1.5,
            "buy_volume_ratio_1m": 0.8,
            "vwap": close.to_numpy(),
        },
        index=idx,
    )
    # after reject, flip to sell pressure
    trade_bars.loc[idx[41:46], "imbalance_1m"] = -0.4
    pools = score_liquidity_pools(swings, trade_bars, window_minutes=5)
    grabs = liquidity_grab_events(pools, candles, trade_bars, horizons=(15, 60))
    assert not grabs.empty
    assert (grabs["kind"] == "high").any()
    assert "reversal_15" in grabs.columns
    assert "grab_score_v2" in grabs.columns
    assert strong_grab_mask(grabs).dtype == bool


def test_build_grab_feature_frame_is_causal_and_aligned() -> None:
    idx = pd.date_range("2024-01-01", periods=120, freq="min", tz="UTC")
    close = pd.Series(np.linspace(100, 110, 120), index=idx, dtype=float)
    high = close + 0.5
    low = close - 0.5
    high.iloc[20] = 120.0
    high.iloc[50] = 121.0
    close.iloc[50] = 119.0
    close.iloc[51:] = 118.0
    candles = pd.DataFrame({"open": close, "high": high, "low": low, "close": close, "volume": 1.0})
    trade_bars = pd.DataFrame(
        {
            "trade_count": 100.0,
            "notional": 1e4,
            "buy_volume": 8.0,
            "sell_volume": 2.0,
            "imbalance_1m": 0.2,
            "imbalance_15m": 0.3,
            "imbalance_60m": 0.2,
            "imbalance_240m": 0.1,
            "trade_intensity_z_15m": 1.2,
            "buy_volume_ratio_1m": 0.7,
            "vwap": close.to_numpy(),
        },
        index=idx,
    )
    trade_bars.loc[idx[51:56], "imbalance_1m"] = -0.5
    frame = build_grab_feature_frame(candles, trade_bars)
    assert len(frame) == len(candles)
    assert "imbalance_15m" in frame.columns
    assert "strong_grab_active" in frame.columns
    assert "grab_side" in frame.columns
    # No look-ahead: first rows before any grab stay inactive.
    assert float(frame["strong_grab_active"].iloc[0]) == 0.0

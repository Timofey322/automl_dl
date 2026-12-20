from __future__ import annotations

import numpy as np
import pandas as pd

from automl_dl.bars import dollar_bars, tick_imbalance_bars, tick_rule


def test_tick_rule_persists_on_zero_delta() -> None:
    prices = np.array([100.0, 101.0, 101.0, 101.0, 100.5, 100.5], dtype=float)
    b = tick_rule(prices, initial=1)
    assert list(b) == [1, 1, 1, 1, -1, -1]


def test_tick_rule_initial_when_flat_start() -> None:
    prices = np.array([10.0, 10.0, 11.0], dtype=float)
    b = tick_rule(prices, initial=-1)
    assert list(b) == [-1, -1, 1]


def test_tick_imbalance_bars_produce_ohlcv() -> None:
    idx = pd.date_range("2024-01-01", periods=500, freq="s", tz="UTC")
    rng = np.random.default_rng(0)
    # persistent up moves → imbalance closes bars before hard cap
    prices = 100 + np.cumsum(rng.choice([0.0, 0.01, 0.02], size=500, p=[0.2, 0.3, 0.5]))
    trades = pd.DataFrame(
        {"price": prices, "quantity": rng.uniform(0.001, 0.05, 500)},
        index=idx,
    )
    bars = tick_imbalance_bars(trades, expected_ticks=30, ew_window=10, min_ticks=5)
    assert not bars.empty
    assert {"open", "high", "low", "close", "volume", "tick_count", "theta"}.issubset(bars.columns)
    assert (bars["high"] >= bars["low"]).all()
    assert (bars["tick_count"] >= 5).all()


def test_dollar_bars_close_when_notional_reaches_threshold() -> None:
    idx = pd.date_range("2024-01-01", periods=4, freq="min", tz="UTC")
    candles = pd.DataFrame(
        {
            "open": [10.0, 11.0, 12.0, 13.0],
            "high": [10.5, 11.5, 12.5, 13.5],
            "low": [9.5, 10.5, 11.5, 12.5],
            "close": [11.0, 12.0, 13.0, 14.0],
            "volume": [1.0, 1.0, 1.0, 1.0],
        },
        index=idx,
    )
    notional = pd.Series([3.0, 3.0, 1.0, 5.0], index=idx)
    bars = dollar_bars(candles, notional, threshold=5.0)
    assert len(bars) == 2
    assert bars.iloc[0]["open"] == 10.0
    assert bars.iloc[0]["close"] == 12.0
    assert bars.iloc[0]["n_minutes"] == 2
    assert bars.index[0] == idx[1]
    assert bars.iloc[1]["close"] == 14.0

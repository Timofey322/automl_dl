from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from automl_dl.trading import RiskEngine, RiskParameters, backtest_signals, trading_metrics


def test_backtest_uses_stop_when_both_barriers_hit() -> None:
    index = pd.date_range("2026-01-01", periods=3, freq="15min", tz="UTC")
    candles = pd.DataFrame(
        {
            "open": [100.0, 100.0, 100.0],
            "high": [100.0, 103.0, 100.0],
            "low": [100.0, 98.0, 100.0],
            "close": [100.0, 100.0, 100.0],
        },
        index=index,
    )
    signals = pd.DataFrame(
        {
            "side": [1, 0, 0],
            "take_profit_return": [0.02, 0.0, 0.0],
            "stop_loss_return": [0.01, 0.0, 0.0],
            "max_holding_bars": [2, 0, 0],
        },
        index=index,
    )

    trades, equity = backtest_signals(
        candles,
        signals,
        fee_rate=0.0,
        slippage_rate=0.0,
    )
    metrics = trading_metrics(trades, equity, periods_per_year=365 * 24 * 4)

    assert trades.iloc[0]["exit_reason"] == "stop"
    assert trades.iloc[0]["net_return"] == pytest.approx(-0.01)
    assert metrics["trade_count"] == 1.0


def test_risk_engine_blocks_long_after_high_sweep_grab() -> None:
    engine = RiskEngine(
        RiskParameters(min_confidence=0.55, min_edge_after_costs=0.0, round_trip_cost=0.0)
    )
    probs = np.array([0.1, 0.1, 0.8])  # long
    quantiles = np.array([-0.01, 0.02, 0.04])
    blocked = engine.decide(
        direction_probabilities=probs,
        return_quantiles=quantiles,
        atr_return=0.01,
        strong_grab_active=True,
        grab_side=-1,
    )
    allowed = engine.decide(
        direction_probabilities=probs,
        return_quantiles=quantiles,
        atr_return=0.01,
        strong_grab_active=False,
        grab_side=0,
    )
    assert blocked.side == 0
    assert allowed.side == 1


def test_risk_engine_blocks_short_after_low_sweep_grab() -> None:
    engine = RiskEngine(
        RiskParameters(min_confidence=0.55, min_edge_after_costs=0.0, round_trip_cost=0.0)
    )
    probs = np.array([0.8, 0.1, 0.1])  # short
    quantiles = np.array([-0.04, -0.02, 0.01])
    blocked = engine.decide(
        direction_probabilities=probs,
        return_quantiles=quantiles,
        atr_return=0.01,
        strong_grab_active=True,
        grab_side=1,
    )
    assert blocked.side == 0

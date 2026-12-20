"""Walk-forward ablations: candles vs +trade vs +grab vs +Risk grab filter."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from automl_dl.data import BinanceOHLCVStore, mark_candle_availability
from automl_dl.experiments import run_baseline_walk_forward
from automl_dl.liquidity import build_grab_feature_frame
from automl_dl.pipeline import build_baseline_table
from automl_dl.trading import RiskEngine, RiskParameters, backtest_signals, trading_metrics
from automl_dl.validation import PurgedWalkForwardSplit

SYMBOL = "BTC/USDT"
DECISION = "15m"
HORIZON = 16
DATA = Path("data")
OUT = Path("artifacts/grab_ablation")
WINDOW_START = "2024-10-01"
WINDOW_END = "2024-11-01"


def _load_trade_grab() -> pd.DataFrame:
    store = BinanceOHLCVStore(DATA)
    candles = store.load(SYMBOL, "1m")
    candles.index = pd.to_datetime(candles.index, utc=True)
    candles = candles.loc[(candles.index >= WINDOW_START) & (candles.index < WINDOW_END)]
    feat_path = DATA / "raw" / "BTC-USDT" / "trade_features" / "2024-10_1m.parquet"
    trade_bars = pd.read_parquet(feat_path).sort_index()
    trade_bars.index = pd.to_datetime(trade_bars.index, utc=True)
    print(f"building grab features on {len(candles):,} 1m bars...")
    return build_grab_feature_frame(candles, trade_bars)


def _slice_frames(store: BinanceOHLCVStore) -> dict[str, pd.DataFrame]:
    frames = {}
    for tf in ("5m", "15m", "1h", "4h"):
        frame = store.load(SYMBOL, tf)
        frame.index = pd.to_datetime(frame.index, utc=True)
        frames[tf] = frame.loc[(frame.index >= WINDOW_START) & (frame.index < WINDOW_END)].copy()
    return frames


def _run_one(
    name: str,
    frames: dict[str, pd.DataFrame],
    trade_grab: pd.DataFrame,
    *,
    use_trade_grab_features: bool,
    use_risk_filter: bool,
) -> dict[str, float]:
    table = build_baseline_table(
        frames,
        decision_timeframe=DECISION,
        horizon=HORIZON,
        trade_grab_features=trade_grab if use_trade_grab_features else None,
    )
    if use_risk_filter and not use_trade_grab_features:
        tg = trade_grab.sort_index().add_prefix("tg_")
        table = pd.merge_asof(
            table.sort_index(),
            tg,
            left_index=True,
            right_index=True,
            direction="backward",
            allow_exact_matches=True,
        )
        tg_cols = [c for c in table.columns if c.startswith("tg_")]
        table[tg_cols] = table[tg_cols].fillna(0.0)

    if len(table) < 200:
        raise RuntimeError(f"{name}: only {len(table)} rows")

    timeframes = ("5m", "15m", "1h", "4h")
    feature_columns = [
        c
        for c in table.columns
        if any(c.startswith(f"{tf}_") for tf in timeframes)
        or (use_trade_grab_features and c.startswith("tg_"))
    ]
    # Ablation 2: only imbalance-like trade cols (no grab pulse/side if we want pure imbalance)
    if name == "candles_plus_imbalance":
        feature_columns = [
            c
            for c in feature_columns
            if not c.startswith("tg_")
            or any(x in c for x in ("imbalance_", "trade_intensity_z_"))
        ]

    test_size = max(40, len(table) // 8)
    splitter = PurgedWalkForwardSplit(
        n_splits=2,
        test_size=test_size,
        label_horizon=HORIZON,
        embargo=HORIZON,
        min_train_size=max(80, len(table) // 3),
    )
    result = run_baseline_walk_forward(
        table,
        feature_columns=feature_columns,
        return_column=f"return_h{HORIZON}",
        splitter=splitter,
    )

    engine = RiskEngine(RiskParameters(round_trip_cost=0.0024, max_holding_bars=HORIZON))
    pred_index = result.predictions.index
    atr = table[f"{DECISION}_atr_pct"].reindex(pred_index).to_numpy(dtype=float)
    active = (
        table["tg_strong_grab_active"].reindex(pred_index).fillna(0.0).to_numpy(dtype=float)
        if use_risk_filter and "tg_strong_grab_active" in table.columns
        else None
    )
    sides = (
        table["tg_grab_side"].reindex(pred_index).fillna(0.0).to_numpy(dtype=float)
        if use_risk_filter and "tg_grab_side" in table.columns
        else None
    )
    rows = []
    for i, ((_, prediction), atr_return) in enumerate(
        zip(result.predictions.iterrows(), atr, strict=True)
    ):
        signal = engine.decide(
            direction_probabilities=prediction[
                ["probability_short", "probability_flat", "probability_long"]
            ].to_numpy(dtype=float),
            return_quantiles=prediction[["return_q0.1", "return_q0.5", "return_q0.9"]].to_numpy(
                dtype=float
            ),
            atr_return=float(atr_return),
            strong_grab_active=bool(active[i] > 0.5) if active is not None else False,
            grab_side=int(sides[i]) if sides is not None else 0,
        )
        rows.append(
            {
                "side": signal.side,
                "take_profit_return": signal.take_profit_return,
                "stop_loss_return": signal.stop_loss_return,
                "max_holding_bars": signal.max_holding_bars,
            }
        )
    signals = pd.DataFrame(rows, index=pred_index)
    candles = mark_candle_availability(
        frames[DECISION][["open", "high", "low", "close"]],
        DECISION,
    ).loc[pred_index]
    trades, equity = backtest_signals(candles, signals)
    trade_m = trading_metrics(trades, equity, periods_per_year=365 * 24 * 4)

    # Conditional: among prediction rows with active strong grab, fraction where
    # model+risk side matches grab_side (reversal direction).
    cond: dict[str, float] = {}
    if "tg_strong_grab_active" in table.columns and "tg_grab_side" in table.columns:
        aligned = table.reindex(pred_index)
        mask = aligned["tg_strong_grab_active"].fillna(0.0) > 0.5
        if int(mask.sum()) > 0:
            want = aligned.loc[mask, "tg_grab_side"].astype(int)
            got = signals.loc[mask, "side"].astype(int)
            cond["grab_active_n"] = float(mask.sum())
            cond["grab_side_match_rate"] = float((got == want).mean())
            cond["grab_against_rate"] = float(((got != 0) & (got != want)).mean())
            cond["grab_flat_rate"] = float((got == 0).mean())

    return {
        "name": name,
        "rows": float(len(table)),
        "n_features": float(len(feature_columns)),
        **{f"model_{k}": float(v) for k, v in result.metrics.items() if np.isfinite(v)},
        **{f"trading_{k}": float(v) for k, v in trade_m.items() if np.isfinite(v)},
        **cond,
    }


def main() -> None:
    store = BinanceOHLCVStore(DATA)
    frames = _slice_frames(store)
    trade_grab = _load_trade_grab()
    print("strong_grab pulses:", int(trade_grab["strong_grab"].sum()))

    specs = [
        ("candles_only", False, False),
        ("candles_plus_imbalance", True, False),
        ("candles_plus_grab", True, False),
        ("candles_plus_grab_risk", True, True),
    ]
    # candles_plus_imbalance uses subset of tg_ cols inside _run_one via name branch.
    results = []
    for name, use_tg, use_risk in specs:
        print(f"=== {name} ===")
        metrics = _run_one(
            name,
            frames,
            trade_grab,
            use_trade_grab_features=use_tg,
            use_risk_filter=use_risk,
        )
        results.append(metrics)
        print(json.dumps(metrics, indent=2))

    OUT.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(results).set_index("name")
    df.to_csv(OUT / "ablation_summary.csv")
    (OUT / "ablation_summary.json").write_text(df.to_json(indent=2), encoding="utf-8")
    print(f"wrote {OUT / 'ablation_summary.csv'}")


if __name__ == "__main__":
    main()

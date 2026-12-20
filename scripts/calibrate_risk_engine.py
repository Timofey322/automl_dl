"""Grid-search RiskEngine thresholds on HGB predictions (BTC 2024-01..10)."""

from __future__ import annotations

import json
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from automl_dl.data import BinanceOHLCVStore, mark_candle_availability
from automl_dl.features import add_market_features
from automl_dl.labels import forward_return_targets, triple_barrier_labels
from automl_dl.models import GradientBoostingBaseline
from automl_dl.pipeline import DEFAULT_FEATURES
from automl_dl.trading import RiskEngine, RiskParameters, backtest_signals, trading_metrics
from automl_dl.validation import PurgedWalkForwardSplit

SYMBOL = "BTC/USDT"
DECISION = "15m"
HORIZON = 16
DATA = Path("data")
OUT = Path("artifacts/risk_calibration")
WINDOW_START = "2024-01-01"
WINDOW_END = "2024-11-01"
QUANTILES = (0.1, 0.5, 0.9)


def load_panel() -> tuple[pd.DataFrame, pd.DataFrame]:
    store = BinanceOHLCVStore(DATA)
    candles = store.load(SYMBOL, DECISION)
    candles.index = pd.to_datetime(candles.index, utc=True)
    candles = candles.loc[(candles.index >= WINDOW_START) & (candles.index < WINDOW_END)].copy()
    featured = add_market_features(candles)
    labels = triple_barrier_labels(featured, horizon=HORIZON)
    returns = forward_return_targets(featured, (HORIZON,))
    panel = featured[list(DEFAULT_FEATURES)].join(labels).join(returns)

    grab = pd.concat(
        [pd.read_parquet(p) for p in sorted((DATA / "raw" / "BTC-USDT" / "grab_features").glob("*_1m.parquet"))]
    ).sort_index()
    grab.index = pd.to_datetime(grab.index, utc=True)
    grab = grab[~grab.index.duplicated(keep="last")].add_prefix("tg_")
    panel = pd.merge_asof(
        panel.sort_index(),
        grab,
        left_index=True,
        right_index=True,
        direction="backward",
    )
    tg_cols = [c for c in panel.columns if c.startswith("tg_")]
    panel[tg_cols] = panel[tg_cols].fillna(0.0)
    since = panel["tg_bars_since_strong_grab"]
    panel["tg_strong_grab_active"] = (since.notna() & since.le(15)).astype(float)
    panel = panel.dropna(subset=[*DEFAULT_FEATURES, "label", f"return_h{HORIZON}"])
    return panel, candles


def hgb_oof_predictions(panel: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    x = panel[cols].to_numpy(dtype=float)
    y = panel["label"].to_numpy(dtype=int)
    r = panel[f"return_h{HORIZON}"].to_numpy(dtype=float)
    n = len(panel)
    splitter = PurgedWalkForwardSplit(
        n_splits=3,
        test_size=max(100, n // 10),
        label_horizon=HORIZON,
        embargo=HORIZON,
        min_train_size=max(300, n // 3),
    )
    parts = []
    for fold, (tr, va) in enumerate(splitter.split(n)):
        model = GradientBoostingBaseline(quantiles=QUANTILES, max_iter=150)
        model.fit(x[tr], y[tr], r[tr])
        probs = model.predict_probabilities(x[va])
        qs = model.predict_quantiles(x[va])
        parts.append(
            pd.DataFrame(
                {
                    "probability_short": probs[:, 0],
                    "probability_flat": probs[:, 1],
                    "probability_long": probs[:, 2],
                    "return_q0.1": qs[:, 0],
                    "return_q0.5": qs[:, 1],
                    "return_q0.9": qs[:, 2],
                    "fold": fold,
                },
                index=panel.index[va],
            )
        )
    return pd.concat(parts).sort_index()


def evaluate(
    panel: pd.DataFrame,
    candles: pd.DataFrame,
    preds: pd.DataFrame,
    *,
    min_confidence: float,
    min_edge: float,
    grab_filter: bool,
) -> dict[str, float]:
    engine = RiskEngine(
        RiskParameters(
            min_confidence=min_confidence,
            min_edge_after_costs=min_edge,
            round_trip_cost=0.0024,
            max_holding_bars=HORIZON,
        )
    )
    aligned = panel.reindex(preds.index)
    atr = aligned["atr_pct"].ffill().fillna(0.01).to_numpy(dtype=float).reshape(-1)
    active = aligned["tg_strong_grab_active"].fillna(0.0).to_numpy(dtype=float).reshape(-1)
    sides = aligned["tg_grab_side"].fillna(0.0).to_numpy(dtype=float).reshape(-1)
    pred_rows = preds.reset_index(drop=True)
    rows = []
    for i in range(len(pred_rows)):
        row = pred_rows.iloc[i]
        signal = engine.decide(
            direction_probabilities=row[
                ["probability_short", "probability_flat", "probability_long"]
            ].to_numpy(dtype=float),
            return_quantiles=row[["return_q0.1", "return_q0.5", "return_q0.9"]].to_numpy(
                dtype=float
            ),
            atr_return=float(atr[i]),
            strong_grab_active=bool(grab_filter and active[i] > 0.5),
            grab_side=int(sides[i]) if grab_filter else 0,
        )
        rows.append(
            {
                "side": signal.side,
                "take_profit_return": signal.take_profit_return,
                "stop_loss_return": signal.stop_loss_return,
                "max_holding_bars": signal.max_holding_bars,
            }
        )
    signals = pd.DataFrame(rows, index=preds.index)
    avail = mark_candle_availability(candles[["open", "high", "low", "close"]], DECISION).loc[
        preds.index
    ]
    trades, equity = backtest_signals(avail, signals)
    metrics = trading_metrics(trades, equity, periods_per_year=365 * 24 * 4)
    return {
        "min_confidence": min_confidence,
        "min_edge_after_costs": min_edge,
        "grab_filter": float(grab_filter),
        "trade_count": float(metrics.get("trade_count", 0.0)),
        "total_return": float(metrics.get("total_return", 0.0)),
        "max_drawdown": float(metrics.get("max_drawdown", 0.0)),
        "win_rate": float(metrics.get("win_rate", 0.0)),
        "profit_factor": float(metrics.get("profit_factor", 0.0)),
        "sharpe": float(metrics.get("sharpe", 0.0)),
    }


def main() -> None:
    print("loading panel...", flush=True)
    panel, candles = load_panel()
    cols = list(DEFAULT_FEATURES) + [c for c in panel.columns if c.startswith("tg_")]
    print(f"rows={len(panel)} feats={len(cols)}; fitting OOF HGB...", flush=True)
    preds = hgb_oof_predictions(panel, cols)
    print(f"oof preds={len(preds)}", flush=True)

    conf_grid = [0.45, 0.55, 0.65, 0.75, 0.85]
    edge_grid = [0.0, 0.001, 0.002, 0.004, 0.008]
    rows = []
    for conf, edge, grab in product(conf_grid, edge_grid, [False, True]):
        m = evaluate(panel, candles, preds, min_confidence=conf, min_edge=edge, grab_filter=grab)
        rows.append(m)
        print(
            f"conf={conf:.2f} edge={edge:.3f} grab={grab} "
            f"trades={m['trade_count']:.0f} ret={m['total_return']:.4f} dd={m['max_drawdown']:.4f}",
            flush=True,
        )

    df = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "risk_grid.csv", index=False)

    # Prefer positive/least-negative return with enough trades; else max return.
    tradable = df[df["trade_count"] >= 5].copy()
    pool = tradable if not tradable.empty else df
    best = pool.sort_values(
        ["total_return", "max_drawdown", "trade_count"],
        ascending=[False, False, False],
    ).iloc[0]
    best.to_json(OUT / "best_risk_params.json")
    print("\nBEST:", best.to_dict(), flush=True)
    print(f"wrote {OUT}", flush=True)


if __name__ == "__main__":
    main()

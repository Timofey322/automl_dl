"""Zero-shot Chronos-2 vs calibrated HGB RiskEngine on BTC 15m (2024-01..10)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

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
CONTEXT = 128
DATA = Path("data")
OUT = Path("artifacts/model_bakeoff")
WINDOW_START = "2024-01-01"
WINDOW_END = "2024-11-01"
QUANTILES = (0.1, 0.5, 0.9)
# From artifacts/risk_calibration/best_risk_params.json
BEST_CONF = 0.75
BEST_EDGE = 0.0
STRIDE = 4  # evaluate every 4th OOS bar for Chronos runtime


def load_panel() -> tuple[pd.DataFrame, pd.DataFrame]:
    store = BinanceOHLCVStore(DATA)
    candles = store.load(SYMBOL, DECISION)
    candles.index = pd.to_datetime(candles.index, utc=True)
    candles = candles.loc[(candles.index >= WINDOW_START) & (candles.index < WINDOW_END)].copy()
    featured = add_market_features(candles)
    labels = triple_barrier_labels(featured, horizon=HORIZON)
    returns = forward_return_targets(featured, (HORIZON,))
    panel = featured[list(DEFAULT_FEATURES)].join(labels).join(returns)
    panel = panel.join(candles[["close"]], how="left")
    grab = pd.concat(
        [
            pd.read_parquet(p)
            for p in sorted((DATA / "raw" / "BTC-USDT" / "grab_features").glob("*_1m.parquet"))
        ]
    ).sort_index()
    grab.index = pd.to_datetime(grab.index, utc=True)
    grab = grab[~grab.index.duplicated(keep="last")].add_prefix("tg_")
    panel = pd.merge_asof(
        panel.sort_index(), grab, left_index=True, right_index=True, direction="backward"
    )
    tg_cols = [c for c in panel.columns if c.startswith("tg_")]
    panel[tg_cols] = panel[tg_cols].fillna(0.0)
    since = panel["tg_bars_since_strong_grab"]
    panel["tg_strong_grab_active"] = (since.notna() & since.le(15)).astype(float)
    panel = panel.dropna(subset=[*DEFAULT_FEATURES, "label", f"return_h{HORIZON}", "close"])
    return panel, candles


def oos_indices(n: int) -> list[np.ndarray]:
    splitter = PurgedWalkForwardSplit(
        n_splits=3,
        test_size=max(100, n // 10),
        label_horizon=HORIZON,
        embargo=HORIZON,
        min_train_size=max(300, n // 3),
    )
    return [np.asarray(va) for _, va in splitter.split(n)]


def backtest(
    panel: pd.DataFrame,
    candles: pd.DataFrame,
    preds: pd.DataFrame,
    *,
    grab_filter: bool,
) -> dict[str, float]:
    engine = RiskEngine(
        RiskParameters(
            min_confidence=BEST_CONF,
            min_edge_after_costs=BEST_EDGE,
            round_trip_cost=0.0024,
            max_holding_bars=HORIZON,
        )
    )
    aligned = panel.reindex(preds.index)
    atr = aligned["atr_pct"].ffill().fillna(0.01).to_numpy(dtype=float).reshape(-1)
    active = aligned["tg_strong_grab_active"].fillna(0.0).to_numpy(dtype=float).reshape(-1)
    sides = aligned["tg_grab_side"].fillna(0.0).to_numpy(dtype=float).reshape(-1)
    rows = []
    flat = preds.reset_index(drop=True)
    for i in range(len(flat)):
        row = flat.iloc[i]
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
    return trading_metrics(trades, equity, periods_per_year=365 * 24 * 4)


def run_hgb(panel: pd.DataFrame, candles: pd.DataFrame) -> dict:
    cols = list(DEFAULT_FEATURES) + [c for c in panel.columns if c.startswith("tg_")]
    x = panel[cols].to_numpy(dtype=float)
    y = panel["label"].to_numpy(dtype=int)
    r = panel[f"return_h{HORIZON}"].to_numpy(dtype=float)
    parts = []
    for fold, va in enumerate(oos_indices(len(panel))):
        # train = all before first val index with purge approx via splitter train set
        # rebuild split properly
        pass
    # proper splits
    splitter = PurgedWalkForwardSplit(
        n_splits=3,
        test_size=max(100, len(panel) // 10),
        label_horizon=HORIZON,
        embargo=HORIZON,
        min_train_size=max(300, len(panel) // 3),
    )
    for fold, (tr, va) in enumerate(splitter.split(len(panel))):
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
                },
                index=panel.index[va],
            )
        )
    preds = pd.concat(parts).sort_index()
    m0 = backtest(panel, candles, preds, grab_filter=False)
    m1 = backtest(panel, candles, preds, grab_filter=True)
    return {
        "family": "HGB_calibrated",
        "no_grab_filter": m0,
        "grab_filter": m1,
    }


def _direction_from_return_quantiles(q10: float, q50: float, q90: float) -> np.ndarray:
    """Map return quantiles to crude [short, flat, long] probabilities."""
    # Softmax over signed median / scale
    scale = max(abs(q90 - q10), 1e-4)
    long_logit = q50 / scale
    short_logit = -q50 / scale
    flat_logit = 0.5  # prefer flat unless edge is clear
    logits = np.array([short_logit, flat_logit, long_logit], dtype=float)
    logits -= logits.max()
    ex = np.exp(logits)
    return ex / ex.sum()


def run_chronos(panel: pd.DataFrame, candles: pd.DataFrame) -> dict:
    from chronos import Chronos2Pipeline

    print("loading Chronos-2 (CPU)...", flush=True)
    pipeline = Chronos2Pipeline.from_pretrained("amazon/chronos-2", device_map="cpu")
    close = panel["close"].to_numpy(dtype=float)
    n = len(panel)
    splitter = PurgedWalkForwardSplit(
        n_splits=3,
        test_size=max(100, n // 10),
        label_horizon=HORIZON,
        embargo=HORIZON,
        min_train_size=max(300, n // 3),
    )
    parts = []
    q_levels = [0.1, 0.5, 0.9]
    for fold, (_, va) in enumerate(splitter.split(n)):
        va = np.asarray(va)
        va = va[va >= CONTEXT]
        va = va[::STRIDE]
        print(f"Chronos fold={fold} points={len(va)}", flush=True)
        batch_inputs = []
        keep_idx = []
        for end in va:
            ctx = close[end - CONTEXT + 1 : end + 1]
            if len(ctx) < CONTEXT or not np.isfinite(ctx).all() or np.any(ctx <= 0):
                continue
            batch_inputs.append({"target": np.log(ctx.astype(np.float64))})
            keep_idx.append(int(end))
        if not batch_inputs:
            continue
        # batch in chunks
        chunk = 32
        rows = []
        for start in range(0, len(batch_inputs), chunk):
            sl = slice(start, start + chunk)
            quantiles_list, _mean = pipeline.predict_quantiles(
                batch_inputs[sl],
                prediction_length=HORIZON,
                quantile_levels=q_levels,
            )
            for j, q_tensor in enumerate(quantiles_list):
                # q_tensor: (n_variates, prediction_length, n_quantiles)
                arr = q_tensor.detach().cpu().numpy()
                if arr.ndim == 3:
                    arr = arr[0]
                # last-step log-price quantiles → log-return vs last context
                last = batch_inputs[start + j]["target"][-1]
                q_ret = arr[HORIZON - 1, :] - last
                q10, q50, q90 = float(q_ret[0]), float(q_ret[1]), float(q_ret[2])
                probs = _direction_from_return_quantiles(q10, q50, q90)
                end_i = keep_idx[start + j]
                rows.append(
                    {
                        "probability_short": probs[0],
                        "probability_flat": probs[1],
                        "probability_long": probs[2],
                        "return_q0.1": q10,
                        "return_q0.5": q50,
                        "return_q0.9": q90,
                        "_i": end_i,
                    }
                )
            print(f"  chunk {start}:{start+chunk} done", flush=True)
        part = pd.DataFrame(rows)
        part.index = panel.index[part["_i"].to_numpy()]
        parts.append(part.drop(columns=["_i"]))
    preds = pd.concat(parts).sort_index()
    # drop duplicate indices if any
    preds = preds[~preds.index.duplicated(keep="last")]
    m0 = backtest(panel, candles, preds, grab_filter=False)
    m1 = backtest(panel, candles, preds, grab_filter=True)
    return {
        "family": "Chronos2_zeroshot",
        "n_preds": float(len(preds)),
        "stride": float(STRIDE),
        "no_grab_filter": m0,
        "grab_filter": m1,
    }


def main() -> None:
    print("loading panel...", flush=True)
    panel, candles = load_panel()
    # ensure close present
    if "close" not in panel.columns:
        panel = panel.join(
            candles[["close"]].reindex(panel.index),
            how="left",
        )
    print(f"rows={len(panel)}", flush=True)

    print("=== HGB with calibrated RiskEngine ===", flush=True)
    hgb = run_hgb(panel, candles)
    print(json.dumps(hgb, indent=2, default=float), flush=True)

    print("=== Chronos-2 zero-shot ===", flush=True)
    chronos = run_chronos(panel, candles)
    print(json.dumps(chronos, indent=2, default=float), flush=True)

    OUT.mkdir(parents=True, exist_ok=True)
    summary = {
        "risk_params": {
            "min_confidence": BEST_CONF,
            "min_edge_after_costs": BEST_EDGE,
            "round_trip_cost": 0.0024,
        },
        "hgb": hgb,
        "chronos": chronos,
    }
    (OUT / "chronos_vs_hgb_calibrated.json").write_text(
        json.dumps(summary, indent=2, default=float),
        encoding="utf-8",
    )
    rows = []
    for family, block in [("HGB_calibrated", hgb), ("Chronos2_zeroshot", chronos)]:
        for mode in ("no_grab_filter", "grab_filter"):
            m = block[mode]
            rows.append(
                {
                    "family": family,
                    "mode": mode,
                    "trade_count": m.get("trade_count", 0.0),
                    "total_return": m.get("total_return", 0.0),
                    "max_drawdown": m.get("max_drawdown", 0.0),
                    "win_rate": m.get("win_rate", 0.0),
                    "profit_factor": m.get("profit_factor", 0.0),
                }
            )
    pd.DataFrame(rows).to_csv(OUT / "chronos_vs_hgb_calibrated.csv", index=False)
    print(f"wrote {OUT}", flush=True)


if __name__ == "__main__":
    main()

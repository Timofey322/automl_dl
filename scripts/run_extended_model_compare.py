"""Fast multi-model bake-off on BTC 2024-01..10 (15m decision).

Models: HGB, PatchTST-style, TemporalTransformer, LSTM.
Trade/grab channels from monthly caches (aggTrades already deleted).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from automl_dl.data import BinanceOHLCVStore, mark_candle_availability
from automl_dl.evaluation import forecast_metrics
from automl_dl.features import add_market_features
from automl_dl.labels import forward_return_targets, triple_barrier_labels
from automl_dl.models import (
    DecisionPatchModel,
    GradientBoostingBaseline,
    SequenceLSTMModel,
    TemporalTransformerModel,
    decision_patch_loss,
    sequence_lstm_loss,
    temporal_transformer_loss,
)
from automl_dl.pipeline import DEFAULT_FEATURES
from automl_dl.trading import RiskEngine, RiskParameters, backtest_signals, trading_metrics
from automl_dl.validation import PurgedWalkForwardSplit

SYMBOL = "BTC/USDT"
DECISION = "15m"
HORIZON = 16
CONTEXT = 32
PATCH = 4
DATA = Path("data")
OUT = Path("artifacts/model_bakeoff")
WINDOW_START = "2024-01-01"
WINDOW_END = "2024-11-01"
DEVICE = torch.device("cpu")
EPOCHS = 4
BATCH = 256
LR = 1e-3
QUANTILES = (0.1, 0.5, 0.9)


def log(msg: str) -> None:
    print(msg, flush=True)


class SeqDS(Dataset[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]):
    def __init__(
        self,
        features: np.ndarray,
        labels: np.ndarray,
        returns: np.ndarray,
        indices: np.ndarray,
        context: int,
    ) -> None:
        self.features = features.astype(np.float32)
        self.labels = (labels.astype(np.int64) + 1).clip(0, 2)
        self.returns = returns.astype(np.float32)
        self.valid = indices.astype(np.int64)
        self.valid = self.valid[self.valid >= context - 1]
        self.context = context

    def __len__(self) -> int:
        return len(self.valid)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        end = int(self.valid[i])
        window = self.features[end - self.context + 1 : end + 1]
        mean = window.mean(axis=0, keepdims=True)
        std = np.maximum(window.std(axis=0, keepdims=True), 1e-6)
        window = (window - mean) / std
        return torch.from_numpy(window), torch.tensor(self.labels[end]), torch.tensor(self.returns[end])


def load_panel() -> tuple[pd.DataFrame, pd.DataFrame]:
    store = BinanceOHLCVStore(DATA)
    candles = store.load(SYMBOL, DECISION)
    candles.index = pd.to_datetime(candles.index, utc=True)
    candles = candles.loc[(candles.index >= WINDOW_START) & (candles.index < WINDOW_END)].copy()
    featured = add_market_features(candles)
    labels = triple_barrier_labels(featured, horizon=HORIZON)
    returns = forward_return_targets(featured, (HORIZON,))
    # atr_pct already in DEFAULT_FEATURES; keep a single copy for RiskEngine sizing.
    base = featured[list(DEFAULT_FEATURES)].join(labels).join(returns)

    grab_dir = DATA / "raw" / "BTC-USDT" / "grab_features"
    files = sorted(grab_dir.glob("*_1m.parquet"))
    grab = pd.concat([pd.read_parquet(p) for p in files]).sort_index()
    grab.index = pd.to_datetime(grab.index, utc=True)
    grab = grab[~grab.index.duplicated(keep="last")]
    tg = grab.add_prefix("tg_")
    panel = pd.merge_asof(
        base.sort_index(),
        tg,
        left_index=True,
        right_index=True,
        direction="backward",
        allow_exact_matches=True,
    )
    tg_cols = [c for c in panel.columns if c.startswith("tg_")]
    panel[tg_cols] = panel[tg_cols].fillna(0.0)
    # Tighten activity window to 15 minutes (was 60m on 1m clock → too sticky on 15m).
    if "tg_bars_since_strong_grab" in panel.columns:
        since = panel["tg_bars_since_strong_grab"]
        panel["tg_strong_grab_active"] = (since.notna() & since.le(15)).astype(float)
    panel = panel.dropna(subset=[*DEFAULT_FEATURES, "label", f"return_h{HORIZON}"])
    log(f"panel rows={len(panel):,} strong_active_share={panel['tg_strong_grab_active'].mean():.3f}")
    return panel, candles


def feature_sets(panel: pd.DataFrame) -> dict[str, list[str]]:
    tg_cols = [c for c in panel.columns if c.startswith("tg_")]
    imb = [c for c in tg_cols if any(x in c for x in ("imbalance_", "trade_intensity_z_"))]
    return {
        "candles_only": list(DEFAULT_FEATURES),
        "imbalance": list(DEFAULT_FEATURES) + imb,
        "grab": list(DEFAULT_FEATURES) + tg_cols,
    }


def eval_predictions(
    panel: pd.DataFrame,
    candles: pd.DataFrame,
    preds: pd.DataFrame,
    *,
    risk_filter: bool,
) -> dict[str, float]:
    metrics = forecast_metrics(
        direction_true=preds["actual_direction"].to_numpy(dtype=int),
        direction_predicted=preds["predicted_direction"].to_numpy(dtype=int),
        direction_probabilities=preds[
            ["probability_short", "probability_flat", "probability_long"]
        ].to_numpy(dtype=float),
        return_true=preds["actual_return"].to_numpy(dtype=float),
        return_quantiles=np.column_stack([preds[f"return_q{q:g}"] for q in QUANTILES]),
        quantiles=QUANTILES,
    )
    engine = RiskEngine(RiskParameters(round_trip_cost=0.0024, max_holding_bars=HORIZON))
    # Align by position after reindex to avoid duplicate-index surprises.
    aligned = panel.reindex(preds.index)
    atr = aligned["atr_pct"].ffill().fillna(0.01).to_numpy(dtype=float).reshape(-1)
    active_arr = (
        aligned["tg_strong_grab_active"].fillna(0.0).to_numpy(dtype=float).reshape(-1)
        if risk_filter
        else None
    )
    side_arr = (
        aligned["tg_grab_side"].fillna(0.0).to_numpy(dtype=float).reshape(-1)
        if risk_filter
        else None
    )
    rows = []
    pred_rows = preds.reset_index(drop=True)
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
            strong_grab_active=bool(active_arr[i] > 0.5) if active_arr is not None else False,
            grab_side=int(side_arr[i]) if side_arr is not None else 0,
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
    avail = mark_candle_availability(
        candles[["open", "high", "low", "close"]], DECISION
    ).loc[preds.index]
    trades, equity = backtest_signals(avail, signals)
    trade_m = trading_metrics(trades, equity, periods_per_year=365 * 24 * 4)
    return {
        **{f"model_{k}": float(v) for k, v in metrics.items() if np.isfinite(v)},
        **{f"trading_{k}": float(v) for k, v in trade_m.items() if np.isfinite(v)},
    }


def run_hgb(panel: pd.DataFrame, candles: pd.DataFrame, cols: list[str], risk: bool) -> dict:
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
                    "actual_direction": y[va],
                    "predicted_direction": model.predict_direction(x[va]),
                    "probability_short": probs[:, 0],
                    "probability_flat": probs[:, 1],
                    "probability_long": probs[:, 2],
                    "actual_return": r[va],
                    "return_q0.1": qs[:, 0],
                    "return_q0.5": qs[:, 1],
                    "return_q0.9": qs[:, 2],
                    "fold": fold,
                },
                index=panel.index[va],
            )
        )
    preds = pd.concat(parts).sort_index()
    return eval_predictions(panel, candles, preds, risk_filter=risk)


def run_torch(
    family: str,
    factory,
    loss_fn,
    panel: pd.DataFrame,
    candles: pd.DataFrame,
    cols: list[str],
    risk: bool,
) -> dict:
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
        log(f"  {family} fold={fold} train={len(tr)} val={len(va)} n_feat={x.shape[1]}")
        ds = SeqDS(x, y, r, np.asarray(tr), CONTEXT)
        loader = DataLoader(ds, batch_size=BATCH, shuffle=True)
        model = factory(int(x.shape[1])).to(DEVICE)
        opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
        model.train()
        for _ in range(EPOCHS):
            for xb, yb, rb in loader:
                opt.zero_grad(set_to_none=True)
                out = model(xb.to(DEVICE))
                loss = loss_fn(
                    out,
                    direction=yb.to(DEVICE),
                    future_return=rb.to(DEVICE),
                    quantiles=QUANTILES,
                )
                loss.backward()
                opt.step()
        model.eval()
        rows = []
        with torch.no_grad():
            for end in np.asarray(va):
                if end < CONTEXT - 1:
                    continue
                window = x[end - CONTEXT + 1 : end + 1].astype(np.float32)
                mean = window.mean(axis=0, keepdims=True)
                std = np.maximum(window.std(axis=0, keepdims=True), 1e-6)
                window = (window - mean) / std
                out = model(torch.from_numpy(window).unsqueeze(0).to(DEVICE))
                probs = torch.softmax(out["direction_logits"], dim=-1).squeeze(0).cpu().numpy()
                q = out["return_quantiles"].squeeze(0).cpu().numpy()
                rows.append(
                    {
                        "actual_direction": int(y[end]),
                        "predicted_direction": int(probs.argmax()) - 1,
                        "probability_short": float(probs[0]),
                        "probability_flat": float(probs[1]),
                        "probability_long": float(probs[2]),
                        "actual_return": float(r[end]),
                        "return_q0.1": float(q[0]),
                        "return_q0.5": float(q[1]),
                        "return_q0.9": float(q[2]),
                        "fold": fold,
                        "_i": int(end),
                    }
                )
        part = pd.DataFrame(rows)
        part.index = panel.index[part["_i"].to_numpy()]
        parts.append(part.drop(columns=["_i"]))
    preds = pd.concat(parts).sort_index()
    return eval_predictions(panel, candles, preds, risk_filter=risk)


def main() -> None:
    panel, candles = load_panel()
    sets = feature_sets(panel)
    results: list[dict] = []

    jobs: list[tuple[str, str, bool]] = [
        ("HGB", "candles_only", False),
        ("HGB", "imbalance", False),
        ("HGB", "grab", False),
        ("HGB", "grab", True),
        ("PatchTST", "candles_only", False),
        ("PatchTST", "grab", False),
        ("PatchTST", "grab", True),
        ("TemporalTransformer", "candles_only", False),
        ("TemporalTransformer", "grab", False),
        ("TemporalTransformer", "grab", True),
        ("LSTM", "candles_only", False),
        ("LSTM", "grab", False),
        ("LSTM", "grab", True),
    ]

    def patch_factory(n: int) -> DecisionPatchModel:
        return DecisionPatchModel(
            context_length=CONTEXT,
            patch_length=PATCH,
            input_features=n,
            quantiles=QUANTILES,
            d_model=64,
            n_heads=4,
            n_layers=2,
        )

    def temporal_factory(n: int) -> TemporalTransformerModel:
        return TemporalTransformerModel(
            context_length=CONTEXT,
            input_features=n,
            quantiles=QUANTILES,
            d_model=64,
            n_heads=4,
            n_layers=3,
        )

    def lstm_factory(n: int) -> SequenceLSTMModel:
        return SequenceLSTMModel(input_features=n, quantiles=QUANTILES, hidden_size=64, n_layers=2)

    factories = {
        "PatchTST": (patch_factory, decision_patch_loss),
        "TemporalTransformer": (temporal_factory, temporal_transformer_loss),
        "LSTM": (lstm_factory, sequence_lstm_loss),
    }

    for family, feat_name, risk in jobs:
        ablation = f"{feat_name}{'_risk' if risk else ''}"
        cols = sets["grab" if feat_name == "grab" else feat_name]
        log(f"=== {family} / {ablation} feats={len(cols)} ===")
        if family == "HGB":
            metrics = run_hgb(panel, candles, cols, risk)
        else:
            factory, loss_fn = factories[family]
            metrics = run_torch(family, factory, loss_fn, panel, candles, cols, risk)
        row = {"family": family, "ablation": ablation, "n_features": float(len(cols)), **metrics}
        results.append(row)
        log(
            json.dumps(
                {
                    k: row[k]
                    for k in (
                        "family",
                        "ablation",
                        "trading_total_return",
                        "trading_max_drawdown",
                        "model_balanced_accuracy",
                        "trading_trade_count",
                    )
                },
                indent=2,
            )
        )

    OUT.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(results)
    df.to_csv(OUT / "bakeoff.csv", index=False)
    (OUT / "bakeoff.json").write_text(df.to_json(orient="records", indent=2), encoding="utf-8")
    top = df.sort_values("trading_total_return", ascending=False).head(8)
    log("\nTOP by total_return:")
    log(top[["family", "ablation", "trading_total_return", "trading_max_drawdown", "model_balanced_accuracy"]].to_string(index=False))
    log(f"wrote {OUT}")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        import traceback

        traceback.print_exc()
        sys.exit(1)

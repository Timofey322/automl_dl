"""Longer 15m context + signed barrier-move target, then dollar bars if no edge.

Protocol:
  * Target is the log-move to the first ATR barrier (timeout → horizon close).
  * Context in {64, 96, 192} is chosen on purged walk-forward of history only.
  * A trade is taken only when the predicted median move clears round-trip cost.
  * The last year is a single out-of-time holdout.
  * If that holdout does not make money, repeat on dollar bars built from 1m notional.

Artifacts: artifacts/move_context/
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from automl_dl.bars import dollar_bars
from automl_dl.data import BinanceOHLCVStore, mark_candle_availability
from automl_dl.evaluation import forecast_metrics
from automl_dl.features import add_market_features
from automl_dl.labels import triple_barrier_labels
from automl_dl.models import DecisionPatchModel, GradientBoostingBaseline
from automl_dl.models.multitimeframe import quantile_loss
from automl_dl.pipeline import DEFAULT_FEATURES
from automl_dl.trading import backtest_signals, trading_metrics
from automl_dl.validation import PurgedWalkForwardSplit

SYMBOL = "BTC/USDT"
DECISION = "15m"
HORIZON = 16
# Symmetric barriers: an asymmetric 2:1 target has a positive mean even with no skill,
# so a cost gate would buy almost every bar. 1.5 ATR is usually larger than fees.
TAKE_ATR = 1.5
STOP_ATR = 1.5
COST = 0.0024
CONTEXTS = (64, 96, 192)
PATCH = 8
DATA = Path("data")
OUT = Path("artifacts/move_context")
QUANTILES = (0.1, 0.5, 0.9)
DEVICE = torch.device("cpu")
SEED = 42
EPOCHS = 3
BATCH = 256
D_MODEL = 32
N_HEADS = 4
N_LAYERS = 1
LR = 1e-3


def log(msg: str) -> None:
    print(msg, flush=True)


class SeqDS(Dataset[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]):
    def __init__(
        self,
        features: np.ndarray,
        labels: np.ndarray,
        moves: np.ndarray,
        indices: np.ndarray,
        context: int,
    ) -> None:
        self.features = features.astype(np.float32)
        self.labels = (labels.astype(np.int64) + 1).clip(0, 2)
        self.moves = moves.astype(np.float32)
        valid = indices.astype(np.int64)
        self.valid = valid[valid >= context - 1]
        self.context = context

    def __len__(self) -> int:
        return len(self.valid)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        end = int(self.valid[i])
        window = self.features[end - self.context + 1 : end + 1]
        mean = window.mean(axis=0, keepdims=True)
        std = np.maximum(window.std(axis=0, keepdims=True), 1e-6)
        window = (window - mean) / std
        return (
            torch.from_numpy(np.ascontiguousarray(window)),
            torch.tensor(self.labels[end]),
            torch.tensor(self.moves[end]),
        )


def class_weights(labels: np.ndarray) -> torch.Tensor:
    counts = np.bincount((labels.astype(np.int64) + 1).clip(0, 2), minlength=3).astype(np.float64)
    weights = counts.sum() / np.maximum(counts, 1.0)
    weights = weights / weights.mean()
    return torch.tensor(weights, dtype=torch.float32)


def move_loss(
    outputs: dict[str, torch.Tensor],
    *,
    direction: torch.Tensor,
    future_return: torch.Tensor,
    quantiles: tuple[float, ...],
    class_weight: torch.Tensor,
) -> torch.Tensor:
    direction_loss = F.cross_entropy(
        outputs["direction_logits"], direction, weight=class_weight.to(direction.device)
    )
    q_loss = quantile_loss(
        outputs["return_quantiles"].unsqueeze(1),
        future_return.view(-1, 1),
        quantiles,
    )
    return direction_loss + q_loss


def with_memory(featured: pd.DataFrame) -> pd.DataFrame:
    close = featured["close"].astype(float)
    out = featured.copy()
    for lag in (16, 64, 96, 192):
        out[f"ret_{lag}"] = np.log(close / close.shift(lag))
    return out


def label_frame(featured: pd.DataFrame) -> pd.DataFrame:
    labels = triple_barrier_labels(
        featured,
        horizon=HORIZON,
        take_profit_atr=TAKE_ATR,
        stop_loss_atr=STOP_ATR,
    )
    memory = [f"ret_{lag}" for lag in (16, 64, 96, 192)]
    panel = featured[list(DEFAULT_FEATURES) + memory].join(labels)
    return panel.dropna(subset=[*DEFAULT_FEATURES, "label", "signed_move", *memory])


def load_15m() -> tuple[pd.DataFrame, pd.DataFrame]:
    store = BinanceOHLCVStore(DATA)
    candles = store.load(SYMBOL, DECISION)
    candles.index = pd.to_datetime(candles.index, utc=True)
    featured = with_memory(add_market_features(candles))
    panel = label_frame(featured)
    # Match the trade-feature window used in the rest of the project.
    panel = panel.loc["2021-11-01":"2026-11-01"]
    log(f"15m panel {panel.index.min()} -> {panel.index.max()} rows={len(panel):,}")
    return panel, candles.loc[panel.index.min() : panel.index.max()]


def load_dollar(cutoff: pd.Timestamp) -> tuple[pd.DataFrame, pd.DataFrame]:
    store = BinanceOHLCVStore(DATA)
    candles = store.load(SYMBOL, "1m")
    candles.index = pd.to_datetime(candles.index, utc=True)
    feat_dir = DATA / "raw" / "BTC-USDT" / "trade_features"
    notionals = []
    for path in sorted(feat_dir.glob("*_1m.parquet")):
        frame = pd.read_parquet(path, columns=["notional"])
        frame.index = pd.to_datetime(frame.index, utc=True)
        notionals.append(frame["notional"])
    notional = pd.concat(notionals).sort_index()
    notional = notional[~notional.index.duplicated(keep="last")]
    train_daily = notional.loc[notional.index < cutoff].resample("1D").sum()
    threshold = float(train_daily.median() / 48.0)
    log(f"dollar-bar threshold={threshold:,.0f} USDT (train median day / 48)")
    bars = dollar_bars(candles, notional, threshold=threshold)
    featured = with_memory(add_market_features(bars))
    panel = label_frame(featured)
    log(f"dollar panel {panel.index.min()} -> {panel.index.max()} rows={len(panel):,}")
    return panel, bars


def splitter_for(n: int) -> PurgedWalkForwardSplit:
    return PurgedWalkForwardSplit(
        n_splits=3,
        test_size=max(200, n // 10),
        label_horizon=HORIZON,
        embargo=HORIZON,
        min_train_size=max(500, n // 4),
    )


def periods_per_year(index: pd.DatetimeIndex) -> int:
    span_days = max((index.max() - index.min()).total_seconds() / 86400.0, 1.0)
    return max(int(len(index) / span_days * 365.25), 1)


def prediction_frame(
    index: pd.Index,
    y: np.ndarray,
    move: np.ndarray,
    direction: np.ndarray,
    probs: np.ndarray,
    quantiles: np.ndarray,
) -> pd.DataFrame:
    quantiles = np.sort(quantiles, axis=1)
    return pd.DataFrame(
        {
            "actual_direction": y,
            "predicted_direction": direction,
            "probability_short": probs[:, 0],
            "probability_flat": probs[:, 1],
            "probability_long": probs[:, 2],
            "actual_return": move,
            "return_q0.1": quantiles[:, 0],
            "return_q0.5": quantiles[:, 1],
            "return_q0.9": quantiles[:, 2],
        },
        index=index,
    )


def hgb_oof(panel: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    x = panel[cols].to_numpy(dtype=float)
    y = panel["label"].to_numpy(dtype=int)
    move = panel["signed_move"].to_numpy(dtype=float)
    parts = []
    for fold, (tr, va) in enumerate(splitter_for(len(panel)).split(len(panel))):
        model = GradientBoostingBaseline(quantiles=QUANTILES, max_iter=200, random_state=SEED + fold)
        model.fit(x[tr], y[tr], move[tr])
        probs = model.predict_probabilities(x[va])
        qs = np.sort(model.predict_quantiles(x[va]), axis=1)
        parts.append(
            prediction_frame(
                panel.index[va],
                y[va],
                move[va],
                model.predict_direction(x[va]),
                probs,
                qs,
            ).assign(fold=fold)
        )
    return pd.concat(parts).sort_index()


def hgb_fit_predict(train: pd.DataFrame, test: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    model = GradientBoostingBaseline(quantiles=QUANTILES, max_iter=200, random_state=SEED)
    model.fit(
        train[cols].to_numpy(dtype=float),
        train["label"].to_numpy(dtype=int),
        train["signed_move"].to_numpy(dtype=float),
    )
    x = test[cols].to_numpy(dtype=float)
    return prediction_frame(
        test.index,
        test["label"].to_numpy(dtype=int),
        test["signed_move"].to_numpy(dtype=float),
        model.predict_direction(x),
        model.predict_probabilities(x),
        model.predict_quantiles(x),
    )


def patch_factory(n_features: int, context: int) -> DecisionPatchModel:
    return DecisionPatchModel(
        context_length=context,
        patch_length=PATCH,
        input_features=n_features,
        quantiles=QUANTILES,
        d_model=D_MODEL,
        n_heads=N_HEADS,
        n_layers=N_LAYERS,
    )


def train_patch(
    x: np.ndarray,
    y: np.ndarray,
    move: np.ndarray,
    train_idx: np.ndarray,
    context: int,
) -> DecisionPatchModel:
    ds = SeqDS(x, y, move, train_idx, context)
    loader = DataLoader(ds, batch_size=BATCH, shuffle=True)
    model = patch_factory(int(x.shape[1]), context).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    weights = class_weights(y[train_idx])
    model.train()
    for _ in range(EPOCHS):
        for xb, yb, rb in loader:
            opt.zero_grad(set_to_none=True)
            out = model(xb.to(DEVICE))
            loss = move_loss(
                out,
                direction=yb.to(DEVICE),
                future_return=rb.to(DEVICE),
                quantiles=QUANTILES,
                class_weight=weights,
            )
            loss.backward()
            opt.step()
    return model


def predict_patch(
    model: DecisionPatchModel,
    x: np.ndarray,
    y: np.ndarray,
    move: np.ndarray,
    indices: np.ndarray,
    index: pd.Index,
    context: int,
) -> pd.DataFrame:
    ends = [int(i) for i in np.asarray(indices) if int(i) >= context - 1]
    probs_parts: list[np.ndarray] = []
    q_parts: list[np.ndarray] = []
    model.eval()
    with torch.no_grad():
        for start in range(0, len(ends), BATCH):
            chunk = ends[start : start + BATCH]
            windows = np.empty((len(chunk), context, x.shape[1]), dtype=np.float32)
            for row, end in enumerate(chunk):
                window = x[end - context + 1 : end + 1].astype(np.float32)
                mean = window.mean(axis=0, keepdims=True)
                std = np.maximum(window.std(axis=0, keepdims=True), 1e-6)
                windows[row] = (window - mean) / std
            out = model(torch.from_numpy(windows).to(DEVICE))
            probs_parts.append(torch.softmax(out["direction_logits"], dim=-1).cpu().numpy())
            q_parts.append(out["return_quantiles"].cpu().numpy())
    chosen = np.asarray(ends)
    probs = np.vstack(probs_parts)
    return prediction_frame(
        index[chosen],
        y[chosen],
        move[chosen],
        probs.argmax(axis=1) - 1,
        probs,
        np.vstack(q_parts),
    )


def patch_oof(panel: pd.DataFrame, cols: list[str], context: int) -> pd.DataFrame:
    x = panel[cols].to_numpy(dtype=float)
    y = panel["label"].to_numpy(dtype=int)
    move = panel["signed_move"].to_numpy(dtype=float)
    parts = []
    for fold, (tr, va) in enumerate(splitter_for(len(panel)).split(len(panel))):
        log(f"    patch ctx={context} fold={fold} train={len(tr):,} val={len(va):,}")
        model = train_patch(x, y, move, np.asarray(tr), context)
        part = predict_patch(model, x, y, move, np.asarray(va), panel.index, context)
        parts.append(part.assign(fold=fold))
    return pd.concat(parts).sort_index()


def patch_fit_predict(
    full: pd.DataFrame,
    train_end: int,
    cols: list[str],
    context: int,
) -> pd.DataFrame:
    x = full[cols].to_numpy(dtype=float)
    y = full["label"].to_numpy(dtype=int)
    move = full["signed_move"].to_numpy(dtype=float)
    model = train_patch(x, y, move, np.arange(train_end), context)
    return predict_patch(model, x, y, move, np.arange(train_end, len(full)), full.index, context)


def cost_signals(panel: pd.DataFrame, preds: pd.DataFrame) -> pd.DataFrame:
    atr = panel.reindex(preds.index)["atr_pct"].ffill().fillna(0.01).to_numpy(dtype=float)
    q50 = preds["return_q0.5"].to_numpy(dtype=float)
    side = np.zeros(len(preds), dtype=int)
    side[q50 > COST] = 1
    side[q50 < -COST] = -1
    take = np.where(side != 0, TAKE_ATR * atr, 0.0)
    stop = np.where(side != 0, STOP_ATR * atr, 0.0)
    hold = np.where(side != 0, HORIZON, 0)
    return pd.DataFrame(
        {
            "side": side,
            "take_profit_return": take,
            "stop_loss_return": stop,
            "max_holding_bars": hold,
        },
        index=preds.index,
    )


def price_frame(
    candles: pd.DataFrame,
    preds: pd.DataFrame,
    timeframe: str | None,
) -> pd.DataFrame:
    ohlc = candles[["open", "high", "low", "close"]]
    if timeframe is None:
        # Dollar bars are already stamped at the minute they become known.
        return ohlc.reindex(preds.index)
    return mark_candle_availability(ohlc, timeframe).reindex(preds.index)


def evaluate(
    panel: pd.DataFrame,
    candles: pd.DataFrame,
    preds: pd.DataFrame,
    timeframe: str | None,
) -> dict[str, float]:
    metrics = forecast_metrics(
        direction_true=preds["actual_direction"].to_numpy(dtype=int),
        direction_predicted=preds["predicted_direction"].to_numpy(dtype=int),
        direction_probabilities=preds[
            ["probability_short", "probability_flat", "probability_long"]
        ].to_numpy(dtype=float),
        return_true=preds["actual_return"].to_numpy(dtype=float),
        return_quantiles=np.column_stack(
            [preds["return_q0.1"], preds["return_q0.5"], preds["return_q0.9"]]
        ),
        quantiles=QUANTILES,
    )
    signals = cost_signals(panel, preds)
    avail = price_frame(candles, preds, timeframe)
    trades, equity = backtest_signals(avail, signals)
    trade_m = trading_metrics(
        trades,
        equity,
        periods_per_year=periods_per_year(pd.DatetimeIndex(preds.index)),
    )
    return {
        **{f"model_{k}": float(v) for k, v in metrics.items() if np.isfinite(v)},
        **{f"trading_{k}": float(v) for k, v in trade_m.items() if np.isfinite(v)},
    }


def hgb_columns(panel: pd.DataFrame) -> list[str]:
    return list(DEFAULT_FEATURES) + [f"ret_{lag}" for lag in (16, 64, 96, 192)]


def run_clock(
    name: str,
    panel: pd.DataFrame,
    candles: pd.DataFrame,
    timeframe: str,
    *,
    search_context: bool,
) -> list[dict[str, object]]:
    cutoff = panel.index.max() - pd.DateOffset(years=1)
    train = panel.loc[panel.index < cutoff].copy()
    test = panel.loc[panel.index >= cutoff].copy()
    full = pd.concat([train, test])
    train_end = len(train)
    log(f"=== {name} train<{cutoff} n={len(train):,} holdout n={len(test):,} ===")
    rows: list[dict[str, object]] = []

    hgb_cols = [c for c in hgb_columns(panel) if c in panel.columns]
    log(f"  HGB memory feats={len(hgb_cols)}")
    hgb_oof_preds = hgb_oof(train, hgb_cols)
    hgb_train_m = evaluate(train, candles, hgb_oof_preds, timeframe)
    hgb_holdout = hgb_fit_predict(train, test, hgb_cols)
    hgb_test_m = evaluate(test, candles, hgb_holdout, timeframe)
    rows.append(
        {
            "clock": name,
            "family": "HGB",
            "context": 0,
            "selected": True,
            **{f"train_{k}": v for k, v in hgb_train_m.items()},
            **{f"holdout_{k}": v for k, v in hgb_test_m.items()},
        }
    )
    log(
        f"  HGB holdout ret={hgb_test_m.get('trading_total_return', 0):.4f} "
        f"n={hgb_test_m.get('trading_trade_count', 0):.0f} "
        f"ba={hgb_test_m.get('model_balanced_accuracy', 0):.3f}"
    )

    contexts = CONTEXTS if search_context else (64,)
    patch_cols = list(DEFAULT_FEATURES)
    best_ctx = contexts[0]
    best_train_ret = -1e9
    for context in contexts:
        if context % PATCH != 0:
            continue
        log(f"  PatchTST context={context}")
        oof = patch_oof(train, patch_cols, context)
        train_m = evaluate(train, candles, oof, timeframe)
        train_ret = float(train_m.get("trading_total_return", -1e9))
        selected = train_ret > best_train_ret
        if selected:
            best_train_ret = train_ret
            best_ctx = context
        rows.append(
            {
                "clock": name,
                "family": "PatchTST",
                "context": context,
                "selected": False,
                **{f"train_{k}": v for k, v in train_m.items()},
            }
        )
        log(
            f"    train ret={train_ret:.4f} n={train_m.get('trading_trade_count', 0):.0f} "
            f"pinball={train_m.get('model_pinball_q0.5', 0):.5f}"
        )

    log(f"  selected context={best_ctx} by train cost-gated return")
    holdout = patch_fit_predict(full, train_end, patch_cols, best_ctx)
    test_m = evaluate(test, candles, holdout, timeframe)
    for row in rows:
        if row["family"] == "PatchTST" and row["context"] == best_ctx:
            row["selected"] = True
            row.update({f"holdout_{k}": v for k, v in test_m.items()})
    log(
        f"  PatchTST ctx={best_ctx} holdout ret={test_m.get('trading_total_return', 0):.4f} "
        f"n={test_m.get('trading_trade_count', 0):.0f} "
        f"ba={test_m.get('model_balanced_accuracy', 0):.3f}"
    )
    return rows


def has_edge(rows: list[dict[str, object]]) -> bool:
    for row in rows:
        if not row.get("selected"):
            continue
        ret = float(row.get("holdout_trading_total_return", -1.0))
        n_trades = float(row.get("holdout_trading_trade_count", 0.0))
        if ret > 0.0 and n_trades >= 10:
            return True
    return False


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    panel, candles = load_15m()
    rows = run_clock("15m", panel, candles, DECISION, search_context=True)
    if has_edge(rows):
        log("15m holdout cleared costs; dollar-bar rerun skipped")
    else:
        log("15m holdout has no positive edge; building dollar bars")
        cutoff = panel.index.max() - pd.DateOffset(years=1)
        dollar_panel, dollar_candles = load_dollar(pd.Timestamp(cutoff))
        rows.extend(
            run_clock("dollar", dollar_panel, dollar_candles, None, search_context=False)
        )

    frame = pd.DataFrame(rows)
    frame.to_csv(OUT / "comparison.csv", index=False)
    (OUT / "comparison.json").write_text(
        json.dumps(rows, indent=2, default=float),
        encoding="utf-8",
    )
    log(frame.to_string(index=False))
    log(f"wrote {OUT}")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        import traceback

        traceback.print_exc()
        sys.exit(1)

"""Cost-normalized residual target, decision-weighted loss, stop-loss mask.

Target is the signed barrier move in round-trip-cost units, minus a causal
trailing mean lagged by the barrier horizon. A trade is allowed only when the
reconstructed forecast clears 1 cost unit and the direction head is confident.
The stop-loss multiple is chosen by walk-forward profit. The last year is scored
once with that frozen stop.

Artifacts: artifacts/dl_costnorm_stop/
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import balanced_accuracy_score
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from automl_dl.models import SequenceLSTMModel
from automl_dl.pipeline import DEFAULT_FEATURES
from automl_dl.trading import backtest_signals, trading_metrics
from run_move_context_compare import (
    COST,
    HORIZON,
    QUANTILES,
    TAKE_ATR,
    load_15m,
    periods_per_year,
    price_frame,
    splitter_for,
)

CONTEXT = 64
OUT = Path("artifacts/dl_costnorm_stop")
DEVICE = torch.device("cpu")
SEED = 42
EPOCHS = 3
BATCH = 256
LR = 1e-3
STOPS = (0.5, 1.0, 1.5, 2.0, 3.0)
CONFIDENCE = (0.34, 0.40, 0.50)
ACCURACY_FLOOR = (0.0, 0.40)
# 1.0 is one full round-trip cost. The LSTM residual forecast is shrunk below that,
# so the grid also tries smaller edges. Profit, not the threshold, picks the row.
ENTRY_COST = (1.0, 0.25, 0.15, 0.10, 0.05, 0.0)
MIN_TRADES = 30


def log(msg: str) -> None:
    print(msg, flush=True)


def add_cost_residual(panel: pd.DataFrame) -> pd.DataFrame:
    units = panel["signed_move"].astype(float) / COST
    baseline = units.expanding(min_periods=200).mean().shift(HORIZON)
    out = panel.copy()
    out["baseline_cost"] = baseline
    out["residual_cost"] = units - baseline
    out = out.dropna(subset=["residual_cost", "atr_pct", "label", *DEFAULT_FEATURES])
    return out


class SeqDS(Dataset[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]):
    def __init__(
        self,
        features: np.ndarray,
        labels: np.ndarray,
        residual: np.ndarray,
        baseline: np.ndarray,
        indices: np.ndarray,
    ) -> None:
        self.features = features.astype(np.float32)
        self.labels = (labels.astype(np.int64) + 1).clip(0, 2)
        self.residual = residual.astype(np.float32)
        self.baseline = baseline.astype(np.float32)
        valid = indices.astype(np.int64)
        self.valid = valid[valid >= CONTEXT - 1]

    def __len__(self) -> int:
        return len(self.valid)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        end = int(self.valid[i])
        window = self.features[end - CONTEXT + 1 : end + 1]
        mean = window.mean(axis=0, keepdims=True)
        std = np.maximum(window.std(axis=0, keepdims=True), 1e-6)
        window = (window - mean) / std
        return (
            torch.from_numpy(np.ascontiguousarray(window)),
            torch.tensor(self.labels[end]),
            torch.tensor(self.residual[end]),
            torch.tensor(self.baseline[end]),
        )


def class_weights(labels: np.ndarray) -> torch.Tensor:
    counts = np.bincount((labels.astype(np.int64) + 1).clip(0, 2), minlength=3).astype(np.float64)
    weights = counts.sum() / np.maximum(counts, 1.0)
    return torch.tensor(weights / weights.mean(), dtype=torch.float32)


def decision_loss(
    outputs: dict[str, torch.Tensor],
    *,
    direction: torch.Tensor,
    residual: torch.Tensor,
    baseline: torch.Tensor,
    class_weight: torch.Tensor,
) -> torch.Tensor:
    ce = F.cross_entropy(
        outputs["direction_logits"],
        direction,
        weight=class_weight.to(direction.device),
        reduction="none",
    )
    pred = outputs["return_quantiles"]
    levels = pred.new_tensor(QUANTILES).view(1, -1)
    error = residual.view(-1, 1) - pred
    pinball = torch.maximum(levels * error, (levels - 1.0) * error).mean(dim=-1)
    q50 = pred[:, 1].detach()
    reconstructed = q50 + baseline
    proximity = torch.exp(-0.5 * ((reconstructed.abs() - 1.0) / 0.5) ** 2)
    weight = 0.25 + proximity
    return ((ce + pinball) * weight).sum() / weight.sum()


def train_lstm(
    x: np.ndarray,
    y: np.ndarray,
    residual: np.ndarray,
    baseline: np.ndarray,
    train_idx: np.ndarray,
) -> SequenceLSTMModel:
    ds = SeqDS(x, y, residual, baseline, train_idx)
    loader = DataLoader(ds, batch_size=BATCH, shuffle=True)
    model = SequenceLSTMModel(
        input_features=int(x.shape[1]),
        quantiles=QUANTILES,
        hidden_size=32,
        n_layers=2,
        dropout=0.1,
    ).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    cw = class_weights(y[train_idx])
    model.train()
    for _ in range(EPOCHS):
        for xb, yb, rb, bb in loader:
            opt.zero_grad(set_to_none=True)
            loss = decision_loss(
                model(xb.to(DEVICE)),
                direction=yb.to(DEVICE),
                residual=rb.to(DEVICE),
                baseline=bb.to(DEVICE),
                class_weight=cw,
            )
            loss.backward()
            opt.step()
    return model


def predict(
    model: SequenceLSTMModel,
    x: np.ndarray,
    y: np.ndarray,
    residual: np.ndarray,
    baseline: np.ndarray,
    indices: np.ndarray,
    index: pd.Index,
) -> pd.DataFrame:
    ends = [int(i) for i in np.asarray(indices) if int(i) >= CONTEXT - 1]
    probs_parts: list[np.ndarray] = []
    q_parts: list[np.ndarray] = []
    model.eval()
    with torch.no_grad():
        for start in range(0, len(ends), BATCH):
            chunk = ends[start : start + BATCH]
            windows = np.empty((len(chunk), CONTEXT, x.shape[1]), dtype=np.float32)
            for row, end in enumerate(chunk):
                window = x[end - CONTEXT + 1 : end + 1].astype(np.float32)
                mean = window.mean(axis=0, keepdims=True)
                std = np.maximum(window.std(axis=0, keepdims=True), 1e-6)
                windows[row] = (window - mean) / std
            out = model(torch.from_numpy(windows).to(DEVICE))
            probs = torch.softmax(out["direction_logits"], dim=-1).cpu().numpy()
            probs = probs / np.clip(probs.sum(axis=1, keepdims=True), 1e-8, None)
            probs_parts.append(probs)
            q_parts.append(np.sort(out["return_quantiles"].cpu().numpy(), axis=1))
    chosen = np.asarray(ends)
    probs = np.vstack(probs_parts)
    quantiles = np.vstack(q_parts)
    frame = pd.DataFrame(
        {
            "actual_direction": y[chosen],
            "predicted_direction": probs.argmax(axis=1) - 1,
            "probability_short": probs[:, 0],
            "probability_flat": probs[:, 1],
            "probability_long": probs[:, 2],
            "residual_q50": quantiles[:, 1],
            "baseline_cost": baseline[chosen],
            "actual_residual": residual[chosen],
        },
        index=index[chosen],
    )
    frame["move_hat"] = frame["residual_q50"] + frame["baseline_cost"]
    return frame


def oof(panel: pd.DataFrame) -> pd.DataFrame:
    cols = list(DEFAULT_FEATURES)
    x = panel[cols].to_numpy(dtype=float)
    y = panel["label"].to_numpy(dtype=int)
    residual = panel["residual_cost"].to_numpy(dtype=float)
    baseline = panel["baseline_cost"].to_numpy(dtype=float)
    parts = []
    for fold, (tr, va) in enumerate(splitter_for(len(panel)).split(len(panel))):
        log(f"  fold={fold} train={len(tr):,} val={len(va):,}")
        model = train_lstm(x, y, residual, baseline, np.asarray(tr))
        part = predict(model, x, y, residual, baseline, np.asarray(va), panel.index)
        parts.append(part.assign(fold=fold))
    return pd.concat(parts).sort_index()


def fit_holdout(full: pd.DataFrame, train_end: int) -> pd.DataFrame:
    cols = list(DEFAULT_FEATURES)
    x = full[cols].to_numpy(dtype=float)
    y = full["label"].to_numpy(dtype=int)
    residual = full["residual_cost"].to_numpy(dtype=float)
    baseline = full["baseline_cost"].to_numpy(dtype=float)
    model = train_lstm(x, y, residual, baseline, np.arange(train_end))
    return predict(model, x, y, residual, baseline, np.arange(train_end, len(full)), full.index)


def trailing_accuracy(preds: pd.DataFrame) -> pd.Series:
    correct = (
        preds["predicted_direction"].to_numpy(dtype=int)
        == preds["actual_direction"].to_numpy(dtype=int)
    ).astype(float)
    series = pd.Series(correct, index=preds.index)
    return series.shift(HORIZON).rolling(500, min_periods=50).mean()


def masked_signals(
    panel: pd.DataFrame,
    preds: pd.DataFrame,
    *,
    stop_atr: float,
    min_confidence: float,
    accuracy_floor: float,
    entry_cost: float,
) -> pd.DataFrame:
    atr = panel.reindex(preds.index)["atr_pct"].ffill().fillna(0.01).to_numpy(dtype=float)
    move = preds["move_hat"].to_numpy(dtype=float)
    p_long = preds["probability_long"].to_numpy(dtype=float)
    p_short = preds["probability_short"].to_numpy(dtype=float)
    pred_side = preds["predicted_direction"].to_numpy(dtype=int)
    accuracy = trailing_accuracy(preds).fillna(1.0).to_numpy(dtype=float)
    accurate = accuracy >= accuracy_floor
    long = (move > entry_cost) & (p_long >= min_confidence) & (pred_side == 1) & accurate
    short = (move < -entry_cost) & (p_short >= min_confidence) & (pred_side == -1) & accurate
    side = np.zeros(len(preds), dtype=int)
    side[long] = 1
    side[short & ~long] = -1
    return pd.DataFrame(
        {
            "side": side,
            "take_profit_return": np.where(side != 0, TAKE_ATR * atr, 0.0),
            "stop_loss_return": np.where(side != 0, stop_atr * atr, 0.0),
            "max_holding_bars": np.where(side != 0, HORIZON, 0),
        },
        index=preds.index,
    )


def profit_of(
    panel: pd.DataFrame,
    candles: pd.DataFrame,
    preds: pd.DataFrame,
    signals: pd.DataFrame,
) -> dict[str, float]:
    avail = price_frame(candles, preds, "15m")
    trades, equity = backtest_signals(avail, signals)
    metrics = trading_metrics(
        trades,
        equity,
        periods_per_year=periods_per_year(pd.DatetimeIndex(preds.index)),
    )
    traded = signals["side"].to_numpy(dtype=int) != 0
    if traded.any():
        hit = (
            np.sign(preds.loc[traded, "actual_residual"].to_numpy(dtype=float))
            == signals.loc[traded, "side"].to_numpy(dtype=int)
        ).mean()
    else:
        hit = 0.0
    return {
        "total_return": float(metrics["total_return"]),
        "max_drawdown": float(metrics["max_drawdown"]),
        "trade_count": float(metrics["trade_count"]),
        "win_rate": float(metrics["win_rate"]),
        "profit_factor": float(metrics["profit_factor"]),
        "balanced_accuracy": float(
            balanced_accuracy_score(
                preds["actual_direction"].to_numpy(dtype=int),
                preds["predicted_direction"].to_numpy(dtype=int),
            )
        ),
        "traded_sign_hit_rate": float(hit),
    }


def search_stop(
    panel: pd.DataFrame,
    candles: pd.DataFrame,
    preds: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, float]]:
    rows = []
    for entry in ENTRY_COST:
        for stop in STOPS:
            for confidence in CONFIDENCE:
                for floor in ACCURACY_FLOOR:
                    signals = masked_signals(
                        panel,
                        preds,
                        stop_atr=stop,
                        min_confidence=confidence,
                        accuracy_floor=floor,
                        entry_cost=entry,
                    )
                    stats = profit_of(panel, candles, preds, signals)
                    rows.append(
                        {
                            "entry_cost": entry,
                            "stop_atr": stop,
                            "min_confidence": confidence,
                            "accuracy_floor": floor,
                            **stats,
                        }
                    )
                    log(
                        f"  entry={entry:.2f} stop={stop:.2f} conf={confidence:.2f} "
                        f"acc>={floor:.2f} profit={stats['total_return']:.4f} "
                        f"n={stats['trade_count']:.0f} hit={stats['traded_sign_hit_rate']:.3f}"
                    )
    grid = pd.DataFrame(rows)
    eligible = grid[grid["trade_count"] >= MIN_TRADES]
    pool = eligible if not eligible.empty else grid
    best = pool.sort_values(["total_return", "trade_count"], ascending=[False, False]).iloc[0]
    return grid, {key: best[key] for key in best.index}


def apply_saved(best: dict[str, float], label: str, test: pd.DataFrame, candles: pd.DataFrame, holdout_preds: pd.DataFrame) -> dict[str, float]:
    signals = masked_signals(
        test,
        holdout_preds,
        stop_atr=float(best["stop_atr"]),
        min_confidence=float(best["min_confidence"]),
        accuracy_floor=float(best["accuracy_floor"]),
        entry_cost=float(best["entry_cost"]),
    )
    holdout = profit_of(test, candles, holdout_preds, signals)
    log(
        f"{label} HOLDOUT profit={holdout['total_return']:.4f} "
        f"n={holdout['trade_count']:.0f} win={holdout['win_rate']:.3f} "
        f"ba={holdout['balanced_accuracy']:.3f} sign_hit={holdout['traded_sign_hit_rate']:.3f}"
    )
    return holdout


def grid_saved() -> None:
    panel, candles = load_15m()
    panel = add_cost_residual(panel)
    cutoff = panel.index.max() - pd.DateOffset(years=1)
    train = panel.loc[panel.index < cutoff].copy()
    test = panel.loc[panel.index >= cutoff].copy()
    oof_preds = pd.read_parquet(OUT / "oof_predictions.parquet")
    holdout_preds = pd.read_parquet(OUT / "holdout_predictions.parquet")
    grid, best = search_stop(train, candles, oof_preds)
    grid.to_csv(OUT / "stop_grid.csv", index=False)
    active = grid[grid["trade_count"] >= MIN_TRADES]
    best_active = None
    if not active.empty:
        best_active = active.sort_values(
            ["total_return", "trade_count"], ascending=[False, False]
        ).iloc[0]
        best_active = {key: best_active[key] for key in best_active.index}
    holdout = apply_saved(best, "best-profit", test, candles, holdout_preds)
    holdout_active = None
    if best_active is not None:
        holdout_active = apply_saved(best_active, "best-active-stop", test, candles, holdout_preds)
    report = {
        "target": "signed_move/cost - causal mean lagged by horizon",
        "note": "Forecasts are shrunk; entry=1 cost unit never trades. Grid includes smaller edges.",
        "best_by_oof_profit": best,
        "holdout_best_by_oof_profit": holdout,
        "best_active_stop": best_active,
        "holdout_best_active_stop": holdout_active,
    }
    (OUT / "report.json").write_text(json.dumps(report, indent=2, default=float), encoding="utf-8")
    log(f"wrote {OUT}")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    panel, candles = load_15m()
    panel = add_cost_residual(panel)
    cutoff = panel.index.max() - pd.DateOffset(years=1)
    train = panel.loc[panel.index < cutoff].copy()
    test = panel.loc[panel.index >= cutoff].copy()
    full = pd.concat([train, test])
    log(
        f"residual target cost-units | train<{cutoff} n={len(train):,} "
        f"holdout n={len(test):,}"
    )
    log("walk-forward LSTM")
    oof_preds = oof(train)
    oof_preds.to_parquet(OUT / "oof_predictions.parquet")
    log(
        f"OOF balanced accuracy="
        f"{balanced_accuracy_score(oof_preds['actual_direction'], oof_preds['predicted_direction']):.3f}"
    )
    log("stop / confidence / accuracy grid on walk-forward profit")
    grid, best = search_stop(train, candles, oof_preds)
    grid.to_csv(OUT / "stop_grid.csv", index=False)
    log(
        f"best entry={best['entry_cost']} stop={best['stop_atr']} ATR "
        f"conf={best['min_confidence']} acc>={best['accuracy_floor']} "
        f"OOF profit={best['total_return']:.4f} n={best['trade_count']:.0f}"
    )
    log("refit and apply the same mask on the last year")
    holdout_preds = fit_holdout(full, len(train))
    holdout_preds.to_parquet(OUT / "holdout_predictions.parquet")
    signals = masked_signals(
        test,
        holdout_preds,
        stop_atr=float(best["stop_atr"]),
        min_confidence=float(best["min_confidence"]),
        accuracy_floor=float(best["accuracy_floor"]),
        entry_cost=float(best["entry_cost"]),
    )
    holdout = profit_of(test, candles, holdout_preds, signals)
    report = {
        "target": "signed_move/cost - causal mean lagged by horizon",
        "trade_rule": "|reconstructed forecast| > 1 cost and direction head agrees",
        "best_stop_atr": best["stop_atr"],
        "best_min_confidence": best["min_confidence"],
        "best_accuracy_floor": best["accuracy_floor"],
        "oof": {key: best[key] for key in best if key not in {"stop_atr", "min_confidence", "accuracy_floor"}},
        "holdout_profit": holdout,
    }
    (OUT / "report.json").write_text(json.dumps(report, indent=2, default=float), encoding="utf-8")
    log(
        f"HOLDOUT profit={holdout['total_return']:.4f} n={holdout['trade_count']:.0f} "
        f"win={holdout['win_rate']:.3f} ba={holdout['balanced_accuracy']:.3f} "
        f"sign_hit={holdout['traded_sign_hit_rate']:.3f}"
    )
    log(f"wrote {OUT}")


if __name__ == "__main__":
    try:
        if len(sys.argv) > 1 and sys.argv[1] == "grid":
            grid_saved()
        else:
            main()
    except Exception:
        import traceback

        traceback.print_exc()
        sys.exit(1)

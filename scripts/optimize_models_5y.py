"""Two-stage Optuna HPO on ~5y BTC 15m candles.

Stage A — model quality (balanced accuracy − λ·log_loss).
Stage B — confidence-gated trading on frozen OOF preds (fees in backtest).

Note: on the 5y window HGB quantile medians rarely clear round-trip cost, so the
production RiskEngine (q50 > cost) stays silent. Stage B therefore gates on
direction confidence only; costs still hit via backtest fees/slippage.

Artifacts: artifacts/model_opt_5y/
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import optuna
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from automl_dl.data import BinanceOHLCVStore, mark_candle_availability
from automl_dl.evaluation import forecast_metrics
from automl_dl.features import add_market_features
from automl_dl.labels import forward_return_targets, triple_barrier_labels
from automl_dl.models import DecisionPatchModel, GradientBoostingBaseline, decision_patch_loss
from automl_dl.pipeline import DEFAULT_FEATURES
from automl_dl.trading import backtest_signals, trading_metrics
from automl_dl.validation import PurgedWalkForwardSplit

SYMBOL = "BTC/USDT"
DECISION = "15m"
HORIZON = 16
DATA = Path("data")
OUT = Path("artifacts/model_opt_5y")
WINDOW_YEARS = 5
QUANTILES = (0.1, 0.5, 0.9)
HGB_TRIALS = 30
PATCH_TRIALS = 10
DEVICE = torch.device("cpu")
SEED = 42
LOGLOSS_PENALTY = 0.05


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
        return (
            torch.from_numpy(window),
            torch.tensor(self.labels[end]),
            torch.tensor(self.returns[end]),
        )


def load_panel() -> tuple[pd.DataFrame, pd.DataFrame]:
    store = BinanceOHLCVStore(DATA)
    candles = store.load(SYMBOL, DECISION)
    candles.index = pd.to_datetime(candles.index, utc=True)
    end = candles.index.max()
    start = end - pd.DateOffset(years=WINDOW_YEARS)
    candles = candles.loc[candles.index >= start].copy()
    featured = add_market_features(candles)
    labels = triple_barrier_labels(featured, horizon=HORIZON)
    returns = forward_return_targets(featured, (HORIZON,))
    panel = featured[list(DEFAULT_FEATURES)].join(labels).join(returns)
    panel = panel.dropna(subset=[*DEFAULT_FEATURES, "label", f"return_h{HORIZON}"])
    log(
        f"panel {panel.index.min()} -> {panel.index.max()} "
        f"rows={len(panel):,} years≈{WINDOW_YEARS}"
    )
    return panel, candles.loc[panel.index.min() : panel.index.max()]


def make_splitter(n: int) -> PurgedWalkForwardSplit:
    return PurgedWalkForwardSplit(
        n_splits=4,
        test_size=max(200, n // 12),
        label_horizon=HORIZON,
        embargo=HORIZON,
        min_train_size=max(500, n // 4),
    )


def model_score(metrics: dict[str, float]) -> float:
    return float(metrics["balanced_accuracy"]) - LOGLOSS_PENALTY * float(metrics["log_loss"])


def trading_score(trade_m: dict[str, float]) -> float:
    n_trades = float(trade_m.get("trade_count", 0.0))
    if n_trades < 10:
        return -1.0 + 0.01 * n_trades
    sharpe = float(trade_m.get("sharpe", 0.0))
    mdd = abs(float(trade_m.get("max_drawdown", 0.0)))
    total = float(trade_m.get("total_return", 0.0))
    return sharpe - 2.0 * mdd + 0.5 * total


def confidence_signals(
    preds: pd.DataFrame,
    atr: np.ndarray,
    *,
    min_confidence: float,
    minimum_reward_risk: float = 1.5,
    max_holding_bars: int = HORIZON,
) -> pd.DataFrame:
    """Trade when directional confidence clears the bar (edge paid in fees)."""
    p_short = preds["probability_short"].to_numpy(dtype=float)
    p_long = preds["probability_long"].to_numpy(dtype=float)
    q10 = preds["return_q0.1"].to_numpy(dtype=float)
    q90 = preds["return_q0.9"].to_numpy(dtype=float)

    long_ok = p_long >= min_confidence
    short_ok = p_short >= min_confidence
    side = np.zeros(len(preds), dtype=int)
    side[long_ok] = 1
    side[short_ok & ~long_ok] = -1

    stop = np.zeros(len(preds), dtype=float)
    take = np.zeros(len(preds), dtype=float)
    hold = np.zeros(len(preds), dtype=int)

    if long_ok.any():
        stop_l = np.maximum(np.abs(np.minimum(q10[long_ok], 0.0)), atr[long_ok])
        take_l = np.maximum(np.maximum(q90[long_ok], 0.0), stop_l * minimum_reward_risk)
        stop[long_ok] = stop_l
        take[long_ok] = take_l
        hold[long_ok] = max_holding_bars

    short_mask = short_ok & ~long_ok
    if short_mask.any():
        stop_s = np.maximum(np.maximum(q90[short_mask], 0.0), atr[short_mask])
        take_s = np.maximum(np.abs(q10[short_mask]), stop_s * minimum_reward_risk)
        stop[short_mask] = stop_s
        take[short_mask] = take_s
        hold[short_mask] = max_holding_bars

    return pd.DataFrame(
        {
            "side": side,
            "take_profit_return": take,
            "stop_loss_return": stop,
            "max_holding_bars": hold,
        },
        index=preds.index,
    )


def eval_model(preds: pd.DataFrame) -> dict[str, float]:
    return forecast_metrics(
        direction_true=preds["actual_direction"].to_numpy(dtype=int),
        direction_predicted=preds["predicted_direction"].to_numpy(dtype=int),
        direction_probabilities=preds[
            ["probability_short", "probability_flat", "probability_long"]
        ].to_numpy(dtype=float),
        return_true=preds["actual_return"].to_numpy(dtype=float),
        return_quantiles=np.column_stack([preds[f"return_q{q:g}"] for q in QUANTILES]),
        quantiles=QUANTILES,
    )


def eval_trading(
    panel: pd.DataFrame,
    candles: pd.DataFrame,
    preds: pd.DataFrame,
    *,
    min_confidence: float,
) -> dict[str, float]:
    aligned = panel.reindex(preds.index)
    atr = aligned["atr_pct"].ffill().fillna(0.01).to_numpy(dtype=float).reshape(-1)
    signals = confidence_signals(preds, atr, min_confidence=min_confidence)
    avail = mark_candle_availability(
        candles[["open", "high", "low", "close"]], DECISION
    ).reindex(preds.index)
    trades, equity = backtest_signals(avail, signals)
    return trading_metrics(trades, equity, periods_per_year=365 * 24 * 4)


def run_hgb_oof(
    panel: pd.DataFrame,
    cols: list[str],
    *,
    max_iter: int,
    max_leaf_nodes: int,
    learning_rate: float,
    l2_regularization: float,
    min_samples_leaf: int,
) -> pd.DataFrame:
    x = panel[cols].to_numpy(dtype=float)
    y = panel["label"].to_numpy(dtype=int)
    r = panel[f"return_h{HORIZON}"].to_numpy(dtype=float)
    n = len(panel)
    splitter = make_splitter(n)
    parts = []
    for fold, (tr, va) in enumerate(splitter.split(n)):
        model = GradientBoostingBaseline(
            quantiles=QUANTILES,
            max_iter=max_iter,
            max_leaf_nodes=max_leaf_nodes,
            learning_rate=learning_rate,
            l2_regularization=l2_regularization,
            min_samples_leaf=min_samples_leaf,
            random_state=SEED + fold,
        )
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
    return pd.concat(parts).sort_index()


def run_patch_oof(
    panel: pd.DataFrame,
    cols: list[str],
    *,
    context: int,
    patch_length: int,
    d_model: int,
    n_layers: int,
    n_heads: int,
    epochs: int,
    batch_size: int,
    lr: float,
) -> pd.DataFrame:
    x = panel[cols].to_numpy(dtype=float)
    y = panel["label"].to_numpy(dtype=int)
    r = panel[f"return_h{HORIZON}"].to_numpy(dtype=float)
    n = len(panel)
    splitter = make_splitter(n)
    parts = []
    for fold, (tr, va) in enumerate(splitter.split(n)):
        ds = SeqDS(x, y, r, np.asarray(tr), context)
        if len(ds) < 50:
            continue
        loader = DataLoader(ds, batch_size=batch_size, shuffle=True)
        model = DecisionPatchModel(
            context_length=context,
            patch_length=patch_length,
            input_features=int(x.shape[1]),
            quantiles=QUANTILES,
            d_model=d_model,
            n_heads=n_heads,
            n_layers=n_layers,
        ).to(DEVICE)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
        model.train()
        for _ in range(epochs):
            for xb, yb, rb in loader:
                opt.zero_grad(set_to_none=True)
                out = model(xb.to(DEVICE))
                loss = decision_patch_loss(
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
                if end < context - 1:
                    continue
                window = x[end - context + 1 : end + 1].astype(np.float32)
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
        if not rows:
            continue
        part = pd.DataFrame(rows)
        part.index = panel.index[part["_i"].to_numpy()]
        parts.append(part.drop(columns=["_i"]))
    if not parts:
        raise RuntimeError("PatchTST produced no OOF predictions")
    return pd.concat(parts).sort_index()


def calibrate_confidence(
    panel: pd.DataFrame,
    candles: pd.DataFrame,
    preds: pd.DataFrame,
) -> dict:
    grid = np.round(np.arange(0.35, 0.61, 0.025), 3)
    rows = []
    best: dict | None = None
    for conf in grid:
        trade_m = eval_trading(panel, candles, preds, min_confidence=float(conf))
        score = trading_score(trade_m)
        row = {
            "min_confidence": float(conf),
            "score": score,
            **{k: float(v) for k, v in trade_m.items() if np.isfinite(v)},
        }
        rows.append(row)
        if best is None or score > float(best["score"]):
            best = row
        log(
            f"  conf={conf:.3f} score={score:.4f} "
            f"ret={trade_m.get('total_return', 0):.4f} "
            f"n={trade_m.get('trade_count', 0):.0f} "
            f"mdd={trade_m.get('max_drawdown', 0):.4f}"
        )
    assert best is not None
    return {"grid": rows, "best": best}


def optimize_hgb_model(panel: pd.DataFrame, n_trials: int) -> tuple[optuna.Study, pd.DataFrame]:
    cols = list(DEFAULT_FEATURES)
    storage = f"sqlite:///{(OUT / 'hgb_model_study.db').as_posix()}"
    cache: dict[int, pd.DataFrame] = {}

    def objective(trial: optuna.Trial) -> float:
        params = {
            "max_iter": trial.suggest_int("max_iter", 80, 300, step=20),
            "max_leaf_nodes": trial.suggest_categorical("max_leaf_nodes", [15, 31, 63]),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.12, log=True),
            "l2_regularization": trial.suggest_float("l2_regularization", 0.1, 5.0, log=True),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 10, 80, step=10),
        }
        preds = run_hgb_oof(panel, cols, **params)
        metrics = eval_model(preds)
        score = model_score(metrics)
        for key, value in metrics.items():
            if np.isfinite(value):
                trial.set_user_attr(key, float(value))
        cache[trial.number] = preds
        log(
            f"[HGB {trial.number}] score={score:.4f} "
            f"ba={metrics['balanced_accuracy']:.4f} "
            f"ll={metrics['log_loss']:.4f}"
        )
        return score

    study = optuna.create_study(
        study_name="hgb_model_5y",
        direction="maximize",
        storage=storage,
        load_if_exists=False,
        sampler=optuna.samplers.TPESampler(seed=SEED),
    )
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    best_preds = cache[study.best_trial.number]
    return study, best_preds


def optimize_patch_model(panel: pd.DataFrame, n_trials: int) -> tuple[optuna.Study, pd.DataFrame]:
    cols = list(DEFAULT_FEATURES)
    storage = f"sqlite:///{(OUT / 'patch_model_study.db').as_posix()}"
    cache: dict[int, pd.DataFrame] = {}

    def objective(trial: optuna.Trial) -> float:
        context = trial.suggest_categorical("context", [32, 48, 64])
        patch_length = trial.suggest_categorical("patch_length", [4, 8])
        if context % patch_length != 0:
            raise optuna.TrialPruned()
        d_model = trial.suggest_categorical("d_model", [32, 64])
        n_heads = trial.suggest_categorical("n_heads", [2, 4])
        if d_model % n_heads != 0:
            raise optuna.TrialPruned()
        params = {
            "context": context,
            "patch_length": patch_length,
            "d_model": d_model,
            "n_layers": trial.suggest_int("n_layers", 1, 3),
            "n_heads": n_heads,
            "epochs": trial.suggest_int("epochs", 2, 5),
            "batch_size": trial.suggest_categorical("batch_size", [128, 256]),
            "lr": trial.suggest_float("lr", 3e-4, 3e-3, log=True),
        }
        preds = run_patch_oof(panel, cols, **params)
        metrics = eval_model(preds)
        score = model_score(metrics)
        for key, value in metrics.items():
            if np.isfinite(value):
                trial.set_user_attr(key, float(value))
        cache[trial.number] = preds
        log(
            f"[Patch {trial.number}] score={score:.4f} "
            f"ba={metrics['balanced_accuracy']:.4f} "
            f"ll={metrics['log_loss']:.4f}"
        )
        return score

    study = optuna.create_study(
        study_name="patch_model_5y",
        direction="maximize",
        storage=storage,
        load_if_exists=False,
        sampler=optuna.samplers.TPESampler(seed=SEED + 1),
    )
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    best_preds = cache[study.best_trial.number]
    return study, best_preds


def study_summary(study: optuna.Study, family: str) -> dict:
    best = study.best_trial
    return {
        "family": family,
        "best_value": float(best.value) if best.value is not None else None,
        "best_params": best.params,
        "best_attrs": {k: float(v) for k, v in best.user_attrs.items()},
        "n_trials": len([t for t in study.trials if t.value is not None]),
    }


def main() -> None:
    if OUT.exists():
        for stale in OUT.glob("*.db"):
            stale.unlink()
    OUT.mkdir(parents=True, exist_ok=True)
    panel, candles = load_panel()

    log(f"=== Stage A: HGB model Optuna ({HGB_TRIALS} trials) ===")
    hgb_study, hgb_preds = optimize_hgb_model(panel, HGB_TRIALS)
    hgb_summary = study_summary(hgb_study, "HGB")
    log(json.dumps(hgb_summary, indent=2))
    hgb_preds.to_parquet(OUT / "hgb_best_oof.parquet")

    log("=== Stage B: HGB confidence calibration ===")
    hgb_risk = calibrate_confidence(panel, candles, hgb_preds)
    log(json.dumps(hgb_risk["best"], indent=2))

    log(f"=== Stage A: PatchTST model Optuna ({PATCH_TRIALS} trials) ===")
    patch_study, patch_preds = optimize_patch_model(panel, PATCH_TRIALS)
    patch_summary = study_summary(patch_study, "PatchTST")
    log(json.dumps(patch_summary, indent=2))
    patch_preds.to_parquet(OUT / "patch_best_oof.parquet")

    log("=== Stage B: PatchTST confidence calibration ===")
    patch_risk = calibrate_confidence(panel, candles, patch_preds)
    log(json.dumps(patch_risk["best"], indent=2))

    report = {
        "symbol": SYMBOL,
        "decision_timeframe": DECISION,
        "horizon": HORIZON,
        "window_years": WINDOW_YEARS,
        "panel_start": str(panel.index.min()),
        "panel_end": str(panel.index.max()),
        "n_rows": int(len(panel)),
        "objective_note": (
            "model=BA-0.05*logloss; trading=confidence gate only "
            "(q50 rarely clears round-trip cost on 5y OOF)"
        ),
        "hgb_model": hgb_summary,
        "hgb_risk": hgb_risk["best"],
        "patch_model": patch_summary,
        "patch_risk": patch_risk["best"],
    }
    (OUT / "best.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    pd.DataFrame(hgb_risk["grid"]).to_csv(OUT / "hgb_risk_grid.csv", index=False)
    pd.DataFrame(patch_risk["grid"]).to_csv(OUT / "patch_risk_grid.csv", index=False)

    rows = []
    for family, study in (("HGB", hgb_study), ("PatchTST", patch_study)):
        for t in study.trials:
            if t.value is None:
                continue
            rows.append(
                {
                    "family": family,
                    "number": t.number,
                    "value": t.value,
                    **{f"param_{k}": v for k, v in t.params.items()},
                    **{f"attr_{k}": v for k, v in t.user_attrs.items()},
                }
            )
    pd.DataFrame(rows).to_csv(OUT / "trials.csv", index=False)
    log(f"wrote {OUT}")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        import traceback

        traceback.print_exc()
        sys.exit(1)

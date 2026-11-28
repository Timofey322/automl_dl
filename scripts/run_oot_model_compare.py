"""Walk-forward HPO on history, then final out-of-time holdout = last year.

Protocol (nested temporal CV + OOT holdout):
  1. Panel: BTC 15m + grab channels from monthly caches.
  2. cutoff = panel_end - 1y.
  3. On [start, cutoff): Optuna + purged walk-forward (model score).
  4. Calibrate confidence gate on best-trial OOF (history only).
  5. Retrain on all history < cutoff; evaluate on [cutoff, end].

Artifacts: artifacts/oot_holdout_compare/
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Callable

import numpy as np
import optuna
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
DATA = Path("data")
OUT = Path("artifacts/oot_holdout_compare")
QUANTILES = (0.1, 0.5, 0.9)
DEVICE = torch.device("cpu")
SEED = 42
LOGLOSS_PENALTY = 0.05
HGB_TRIALS = 20
DL_TRIALS = 6
HOLDOUT_YEARS = 1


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
    featured = add_market_features(candles)
    labels = triple_barrier_labels(featured, horizon=HORIZON)
    returns = forward_return_targets(featured, (HORIZON,))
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
    if "tg_bars_since_strong_grab" in panel.columns:
        since = panel["tg_bars_since_strong_grab"]
        panel["tg_strong_grab_active"] = (since.notna() & since.le(15)).astype(float)
    panel = panel.dropna(subset=[*DEFAULT_FEATURES, "label", f"return_h{HORIZON}"])
    # Restrict to grab coverage window.
    panel = panel.loc[panel.index >= grab.index.min()].copy()
    end = min(panel.index.max(), grab.index.max())
    panel = panel.loc[panel.index <= end].copy()
    log(f"panel {panel.index.min()} -> {panel.index.max()} rows={len(panel):,}")
    return panel, candles.loc[panel.index.min() : panel.index.max()]


def feature_sets(panel: pd.DataFrame) -> dict[str, list[str]]:
    tg_cols = [c for c in panel.columns if c.startswith("tg_")]
    return {
        "candles_only": list(DEFAULT_FEATURES),
        "grab": list(DEFAULT_FEATURES) + tg_cols,
    }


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


def confidence_signals(
    preds: pd.DataFrame,
    atr: np.ndarray,
    *,
    min_confidence: float,
) -> pd.DataFrame:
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
        take[long_ok] = np.maximum(np.maximum(q90[long_ok], 0.0), stop_l * 1.5)
        stop[long_ok] = stop_l
        hold[long_ok] = HORIZON
    short_mask = short_ok & ~long_ok
    if short_mask.any():
        stop_s = np.maximum(np.maximum(q90[short_mask], 0.0), atr[short_mask])
        take[short_mask] = np.maximum(np.abs(q10[short_mask]), stop_s * 1.5)
        stop[short_mask] = stop_s
        hold[short_mask] = HORIZON
    return pd.DataFrame(
        {
            "side": side,
            "take_profit_return": take,
            "stop_loss_return": stop,
            "max_holding_bars": hold,
        },
        index=preds.index,
    )


def risk_engine_signals(preds: pd.DataFrame, atr: np.ndarray) -> pd.DataFrame:
    engine = RiskEngine(
        RiskParameters(round_trip_cost=0.0024, max_holding_bars=HORIZON, min_confidence=0.55)
    )
    rows = []
    for i in range(len(preds)):
        row = preds.iloc[i]
        signal = engine.decide(
            direction_probabilities=row[
                ["probability_short", "probability_flat", "probability_long"]
            ].to_numpy(dtype=float),
            return_quantiles=row[["return_q0.1", "return_q0.5", "return_q0.9"]].to_numpy(
                dtype=float
            ),
            atr_return=float(atr[i]),
        )
        rows.append(
            {
                "side": signal.side,
                "take_profit_return": signal.take_profit_return,
                "stop_loss_return": signal.stop_loss_return,
                "max_holding_bars": signal.max_holding_bars,
            }
        )
    return pd.DataFrame(rows, index=preds.index)


def backtest(
    panel: pd.DataFrame,
    candles: pd.DataFrame,
    preds: pd.DataFrame,
    signals: pd.DataFrame,
) -> dict[str, float]:
    avail = mark_candle_availability(
        candles[["open", "high", "low", "close"]], DECISION
    ).reindex(preds.index)
    trades, equity = backtest_signals(avail, signals)
    return {
        k: float(v)
        for k, v in trading_metrics(trades, equity, periods_per_year=365 * 24 * 4).items()
        if np.isfinite(v)
    }


def calibrate_confidence(
    panel: pd.DataFrame,
    candles: pd.DataFrame,
    preds: pd.DataFrame,
) -> float:
    atr = panel.reindex(preds.index)["atr_pct"].ffill().fillna(0.01).to_numpy(dtype=float)
    best_conf, best_score = 0.5, -1e9
    for conf in np.round(np.arange(0.40, 0.61, 0.025), 3):
        signals = confidence_signals(preds, atr, min_confidence=float(conf))
        trade_m = backtest(panel, candles, preds, signals)
        n = trade_m.get("trade_count", 0.0)
        if n < 10:
            score = -1.0 + 0.01 * n
        else:
            score = (
                trade_m.get("sharpe", 0.0)
                - 2.0 * abs(trade_m.get("max_drawdown", 0.0))
                + 0.5 * trade_m.get("total_return", 0.0)
            )
        if score > best_score:
            best_score, best_conf = score, float(conf)
    return best_conf


def hgb_oof(panel: pd.DataFrame, cols: list[str], params: dict[str, Any]) -> pd.DataFrame:
    x = panel[cols].to_numpy(dtype=float)
    y = panel["label"].to_numpy(dtype=int)
    r = panel[f"return_h{HORIZON}"].to_numpy(dtype=float)
    splitter = make_splitter(len(panel))
    parts = []
    for fold, (tr, va) in enumerate(splitter.split(len(panel))):
        model = GradientBoostingBaseline(quantiles=QUANTILES, random_state=SEED + fold, **params)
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


def hgb_fit_predict(
    train: pd.DataFrame,
    test: pd.DataFrame,
    cols: list[str],
    params: dict[str, Any],
) -> pd.DataFrame:
    model = GradientBoostingBaseline(quantiles=QUANTILES, random_state=SEED, **params)
    model.fit(
        train[cols].to_numpy(dtype=float),
        train["label"].to_numpy(dtype=int),
        train[f"return_h{HORIZON}"].to_numpy(dtype=float),
    )
    x = test[cols].to_numpy(dtype=float)
    probs = model.predict_probabilities(x)
    qs = model.predict_quantiles(x)
    return pd.DataFrame(
        {
            "actual_direction": test["label"].to_numpy(dtype=int),
            "predicted_direction": model.predict_direction(x),
            "probability_short": probs[:, 0],
            "probability_flat": probs[:, 1],
            "probability_long": probs[:, 2],
            "actual_return": test[f"return_h{HORIZON}"].to_numpy(dtype=float),
            "return_q0.1": qs[:, 0],
            "return_q0.5": qs[:, 1],
            "return_q0.9": qs[:, 2],
        },
        index=test.index,
    )


def torch_oof(
    panel: pd.DataFrame,
    cols: list[str],
    *,
    factory: Callable[[int], torch.nn.Module],
    loss_fn: Callable[..., torch.Tensor],
    context: int,
    epochs: int,
    batch_size: int,
    lr: float,
) -> pd.DataFrame:
    x = panel[cols].to_numpy(dtype=float)
    y = panel["label"].to_numpy(dtype=int)
    r = panel[f"return_h{HORIZON}"].to_numpy(dtype=float)
    splitter = make_splitter(len(panel))
    parts = []
    for fold, (tr, va) in enumerate(splitter.split(len(panel))):
        ds = SeqDS(x, y, r, np.asarray(tr), context)
        if len(ds) < 50:
            continue
        loader = DataLoader(ds, batch_size=batch_size, shuffle=True)
        model = factory(int(x.shape[1])).to(DEVICE)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
        model.train()
        for _ in range(epochs):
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
        if rows:
            part = pd.DataFrame(rows)
            part.index = panel.index[part["_i"].to_numpy()]
            parts.append(part.drop(columns=["_i"]))
    if not parts:
        raise RuntimeError("No OOF predictions")
    return pd.concat(parts).sort_index()


def torch_fit_predict(
    full_panel: pd.DataFrame,
    train_mask: np.ndarray,
    test_mask: np.ndarray,
    cols: list[str],
    *,
    factory: Callable[[int], torch.nn.Module],
    loss_fn: Callable[..., torch.Tensor],
    context: int,
    epochs: int,
    batch_size: int,
    lr: float,
) -> pd.DataFrame:
    """Train on history indices; predict test indices with causal context from full panel."""
    x = full_panel[cols].to_numpy(dtype=float)
    y = full_panel["label"].to_numpy(dtype=int)
    r = full_panel[f"return_h{HORIZON}"].to_numpy(dtype=float)
    train_idx = np.flatnonzero(train_mask)
    test_idx = np.flatnonzero(test_mask)
    ds = SeqDS(x, y, r, train_idx, context)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True)
    model = factory(int(x.shape[1])).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    model.train()
    for _ in range(epochs):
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
        for end in test_idx:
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
                    "_i": int(end),
                }
            )
    part = pd.DataFrame(rows)
    part.index = full_panel.index[part["_i"].to_numpy()]
    return part.drop(columns=["_i"])


def optimize_hgb(train: pd.DataFrame, cols: list[str], n_trials: int) -> tuple[dict, pd.DataFrame]:
    cache: dict[int, pd.DataFrame] = {}

    def objective(trial: optuna.Trial) -> float:
        params = {
            "max_iter": trial.suggest_int("max_iter", 80, 280, step=20),
            "max_leaf_nodes": trial.suggest_categorical("max_leaf_nodes", [15, 31, 63]),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.12, log=True),
            "l2_regularization": trial.suggest_float("l2_regularization", 0.1, 5.0, log=True),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 10, 80, step=10),
        }
        preds = hgb_oof(train, cols, params)
        metrics = eval_model(preds)
        score = model_score(metrics)
        for k, v in metrics.items():
            if np.isfinite(v):
                trial.set_user_attr(k, float(v))
        cache[trial.number] = preds
        log(f"  [HGB {trial.number}] score={score:.4f} ba={metrics['balanced_accuracy']:.4f}")
        return score

    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=SEED),
    )
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    return dict(study.best_params), cache[study.best_trial.number]


def optimize_torch(
    train: pd.DataFrame,
    cols: list[str],
    *,
    family: str,
    n_trials: int,
) -> tuple[dict, pd.DataFrame]:
    cache: dict[int, pd.DataFrame] = {}

    def objective(trial: optuna.Trial) -> float:
        context = trial.suggest_categorical("context", [32, 48, 64])
        if family == "PatchTST":
            patch_length = trial.suggest_categorical("patch_length", [4, 8])
            if context % patch_length != 0:
                raise optuna.TrialPruned()
        else:
            patch_length = 4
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

        def factory(n: int) -> torch.nn.Module:
            if family == "PatchTST":
                return DecisionPatchModel(
                    context_length=params["context"],
                    patch_length=params["patch_length"],
                    input_features=n,
                    quantiles=QUANTILES,
                    d_model=params["d_model"],
                    n_heads=params["n_heads"],
                    n_layers=params["n_layers"],
                )
            if family == "TemporalTransformer":
                return TemporalTransformerModel(
                    context_length=params["context"],
                    input_features=n,
                    quantiles=QUANTILES,
                    d_model=params["d_model"],
                    n_heads=params["n_heads"],
                    n_layers=params["n_layers"],
                )
            return SequenceLSTMModel(
                input_features=n,
                quantiles=QUANTILES,
                hidden_size=params["d_model"],
                n_layers=params["n_layers"],
            )

        loss_fn = {
            "PatchTST": decision_patch_loss,
            "TemporalTransformer": temporal_transformer_loss,
            "LSTM": sequence_lstm_loss,
        }[family]
        preds = torch_oof(
            train,
            cols,
            factory=factory,
            loss_fn=loss_fn,
            context=params["context"],
            epochs=params["epochs"],
            batch_size=params["batch_size"],
            lr=params["lr"],
        )
        metrics = eval_model(preds)
        score = model_score(metrics)
        for k, v in metrics.items():
            if np.isfinite(v):
                trial.set_user_attr(k, float(v))
        cache[trial.number] = preds
        log(
            f"  [{family} {trial.number}] score={score:.4f} "
            f"ba={metrics['balanced_accuracy']:.4f}"
        )
        return score

    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=SEED + hash(family) % 1000),
    )
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    return dict(study.best_params), cache[study.best_trial.number]


def summarize_holdout(
    *,
    family: str,
    ablation: str,
    params: dict,
    conf: float,
    hist_metrics: dict,
    holdout_preds: pd.DataFrame,
    panel: pd.DataFrame,
    candles: pd.DataFrame,
) -> dict[str, Any]:
    holdout_m = eval_model(holdout_preds)
    atr = panel.reindex(holdout_preds.index)["atr_pct"].ffill().fillna(0.01).to_numpy(dtype=float)
    conf_signals = confidence_signals(holdout_preds, atr, min_confidence=conf)
    conf_trade = backtest(panel, candles, holdout_preds, conf_signals)
    risk_signals = risk_engine_signals(holdout_preds, atr)
    risk_trade = backtest(panel, candles, holdout_preds, risk_signals)
    return {
        "family": family,
        "ablation": ablation,
        "opt_balanced_accuracy": float(hist_metrics.get("balanced_accuracy", np.nan)),
        "opt_model_score": float(model_score(hist_metrics)),
        "holdout_balanced_accuracy": float(holdout_m["balanced_accuracy"]),
        "holdout_log_loss": float(holdout_m["log_loss"]),
        "calibrated_min_confidence": conf,
        "holdout_conf_total_return": conf_trade.get("total_return", 0.0),
        "holdout_conf_max_drawdown": conf_trade.get("max_drawdown", 0.0),
        "holdout_conf_sharpe": conf_trade.get("sharpe", 0.0),
        "holdout_conf_trade_count": conf_trade.get("trade_count", 0.0),
        "holdout_conf_win_rate": conf_trade.get("win_rate", 0.0),
        "holdout_risk_total_return": risk_trade.get("total_return", 0.0),
        "holdout_risk_trade_count": risk_trade.get("trade_count", 0.0),
        "best_params": params,
    }


def run_family(
    family: str,
    ablation: str,
    cols: list[str],
    train: pd.DataFrame,
    test: pd.DataFrame,
    panel: pd.DataFrame,
    candles: pd.DataFrame,
    train_mask: np.ndarray,
    test_mask: np.ndarray,
) -> dict[str, Any]:
    log(f"=== {family} / {ablation} feats={len(cols)} ===")
    if family == "HGB":
        params, oof = optimize_hgb(train, cols, HGB_TRIALS)
        conf = calibrate_confidence(train, candles, oof)
        hist_m = eval_model(oof)
        holdout = hgb_fit_predict(train, test, cols, params)
    else:
        params, oof = optimize_torch(train, cols, family=family, n_trials=DL_TRIALS)
        conf = calibrate_confidence(train, candles, oof)
        hist_m = eval_model(oof)

        def factory(n: int) -> torch.nn.Module:
            if family == "PatchTST":
                return DecisionPatchModel(
                    context_length=int(params["context"]),
                    patch_length=int(params["patch_length"]),
                    input_features=n,
                    quantiles=QUANTILES,
                    d_model=int(params["d_model"]),
                    n_heads=int(params["n_heads"]),
                    n_layers=int(params["n_layers"]),
                )
            if family == "TemporalTransformer":
                return TemporalTransformerModel(
                    context_length=int(params["context"]),
                    input_features=n,
                    quantiles=QUANTILES,
                    d_model=int(params["d_model"]),
                    n_heads=int(params["n_heads"]),
                    n_layers=int(params["n_layers"]),
                )
            return SequenceLSTMModel(
                input_features=n,
                quantiles=QUANTILES,
                hidden_size=int(params["d_model"]),
                n_layers=int(params["n_layers"]),
            )

        loss_fn = {
            "PatchTST": decision_patch_loss,
            "TemporalTransformer": temporal_transformer_loss,
            "LSTM": sequence_lstm_loss,
        }[family]
        holdout = torch_fit_predict(
            panel,
            train_mask,
            test_mask,
            cols,
            factory=factory,
            loss_fn=loss_fn,
            context=int(params["context"]),
            epochs=int(params["epochs"]),
            batch_size=int(params["batch_size"]),
            lr=float(params["lr"]),
        )

    result = summarize_holdout(
        family=family,
        ablation=ablation,
        params=params,
        conf=conf,
        hist_metrics=hist_m,
        holdout_preds=holdout,
        panel=panel,
        candles=candles,
    )
    log(
        json.dumps(
            {
                k: result[k]
                for k in (
                    "family",
                    "ablation",
                    "holdout_balanced_accuracy",
                    "holdout_conf_total_return",
                    "holdout_conf_trade_count",
                    "holdout_risk_trade_count",
                    "calibrated_min_confidence",
                )
            },
            indent=2,
        )
    )
    safe = f"{family}_{ablation}".replace("/", "-")
    holdout.to_parquet(OUT / f"holdout_preds_{safe}.parquet")
    return result


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    panel, candles = load_panel()
    cutoff = panel.index.max() - pd.DateOffset(years=HOLDOUT_YEARS)
    train = panel.loc[panel.index < cutoff].copy()
    test = panel.loc[panel.index >= cutoff].copy()
    train_mask = np.asarray(panel.index < cutoff)
    test_mask = np.asarray(panel.index >= cutoff)
    log(
        f"protocol=nested temporal CV + OOT holdout | "
        f"train<{cutoff} n={len(train):,} | holdout n={len(test):,}"
    )
    sets = feature_sets(panel)
    jobs = [
        ("HGB", "candles_only"),
        ("HGB", "grab"),
        ("PatchTST", "candles_only"),
        ("PatchTST", "grab"),
        ("TemporalTransformer", "candles_only"),
        ("TemporalTransformer", "grab"),
        ("LSTM", "candles_only"),
        ("LSTM", "grab"),
    ]
    results: list[dict[str, Any]] = []
    for family, ablation in jobs:
        cols = sets[ablation]
        row = run_family(
            family,
            ablation,
            cols,
            train,
            test,
            panel,
            candles,
            train_mask,
            test_mask,
        )
        results.append(row)

    # Flatten for CSV (drop nested params into JSON column).
    flat_rows = []
    for row in results:
        flat = {k: v for k, v in row.items() if k != "best_params"}
        flat["best_params_json"] = json.dumps(row["best_params"])
        flat_rows.append(flat)
    df = pd.DataFrame(flat_rows)
    df.to_csv(OUT / "comparison.csv", index=False)
    report = {
        "protocol": {
            "name": "nested_temporal_cv_with_oot_holdout",
            "also_called": [
                "walk-forward optimization with out-of-sample holdout",
                "out-of-time (OOT) evaluation",
                "temporal train/test split with inner purged walk-forward HPO",
            ],
            "symbol": SYMBOL,
            "decision_timeframe": DECISION,
            "horizon": HORIZON,
            "panel_start": str(panel.index.min()),
            "panel_end": str(panel.index.max()),
            "cutoff": str(cutoff),
            "train_rows": int(len(train)),
            "holdout_rows": int(len(test)),
            "hgb_trials": HGB_TRIALS,
            "dl_trials": DL_TRIALS,
        },
        "results": results,
        "ranking_by_holdout_ba": df.sort_values(
            "holdout_balanced_accuracy", ascending=False
        )[["family", "ablation", "holdout_balanced_accuracy", "holdout_conf_total_return"]]
        .to_dict(orient="records"),
        "ranking_by_holdout_conf_return": df.sort_values(
            "holdout_conf_total_return", ascending=False
        )[
            [
                "family",
                "ablation",
                "holdout_conf_total_return",
                "holdout_conf_trade_count",
                "holdout_balanced_accuracy",
            ]
        ].to_dict(orient="records"),
    }
    (OUT / "report.json").write_text(json.dumps(report, indent=2, default=float), encoding="utf-8")
    log("\nRANK by holdout BA:")
    log(
        df.sort_values("holdout_balanced_accuracy", ascending=False)[
            ["family", "ablation", "holdout_balanced_accuracy", "holdout_conf_total_return"]
        ].to_string(index=False)
    )
    log(f"wrote {OUT}")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        import traceback

        traceback.print_exc()
        sys.exit(1)

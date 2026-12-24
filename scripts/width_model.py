"""One model: how wide the next three hours will be.

CatBoost predicts the absolute close-to-close return over the next three
hours. ATR, an EWMA of absolute hourly returns, the stop and the position
size are formulas.

    size = risk / predicted width
    no position when the predicted width is below the round-trip cost

The validation half-year chooses the trees. The test year is only scored.

Usage (PYTHONPATH=scripts):
    python scripts/width_model.py
"""

from __future__ import annotations

import json
from pathlib import Path

import atr_catboost as ac
import next3_dl as base
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor

OUT = Path("reports/width_model")
FEATURES = ac.PRICE_FEATURES
RISK = 10_000.0  # dollars of loss if the move equals the predicted width
COSTS = (0.0004, 0.0010)


def log(message: str) -> None:
    import time

    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def r2(y: np.ndarray, pred: np.ndarray, baseline: np.ndarray) -> float:
    denom = np.sum((y - baseline) ** 2)
    return float(1 - np.sum((y - pred) ** 2) / denom)


def fit_width(train_x, train_y, valid_x, valid_y) -> CatBoostRegressor:
    import optuna

    optuna.logging.set_verbosity(optuna.logging.WARNING)

    def once(params: dict) -> CatBoostRegressor:
        model = CatBoostRegressor(
            loss_function="RMSE",
            iterations=600,
            learning_rate=params["lr"],
            depth=int(params["depth"]),
            l2_leaf_reg=params["l2"],
            early_stopping_rounds=40,
            random_seed=0,
            verbose=False,
            allow_writing_files=False,
            thread_count=-1,
        )
        model.fit(train_x, train_y, eval_set=(valid_x, valid_y))
        return model

    def objective(trial: optuna.Trial) -> float:
        params = {
            "depth": trial.suggest_int("depth", 4, 8),
            "lr": trial.suggest_float("lr", 0.02, 0.2, log=True),
            "l2": trial.suggest_float("l2", 0.3, 30.0, log=True),
        }
        model = once(params)
        pred = model.predict(valid_x)
        score = float(np.mean((pred - valid_y) ** 2))
        log(f"t{trial.number:02d} mse {score:.6f} trees {model.tree_count_}")
        return score

    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=0))
    study.optimize(objective, n_trials=12)
    best = {
        "depth": int(study.best_params["depth"]),
        "lr": float(study.best_params["lr"]),
        "l2": float(study.best_params["l2"]),
    }
    model = once(best)
    model.best_params_ = best  # type: ignore[attr-defined]
    return model


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    data = base.load()
    frame = ac.market_frame(data)
    masks = ac.split_of(data)
    # Formula for a 3-hour width: hourly ATR scaled by sqrt(3), known at t.
    frame["atr3"] = frame["atr_pct"] * np.sqrt(3)
    hour_abs = frame.groupby("asset")["ret_1"].transform(lambda s: s.abs())
    ewm = hour_abs.groupby(frame["asset"]).transform(
        lambda s: s.ewm(span=168, min_periods=24).mean()
    )
    frame["ewm3"] = ewm * np.sqrt(3)
    y = frame["future"].abs()
    ready = y.notna() & np.isfinite(frame[FEATURES + ["atr3", "ewm3"]]).all(axis=1)
    train = masks["train"] & ready.to_numpy()
    valid = masks["val"] & ready.to_numpy()
    test = masks["test"] & ready.to_numpy()
    model = fit_width(
        frame.loc[train, FEATURES].to_numpy(np.float32),
        y[train].to_numpy(np.float64),
        frame.loc[valid, FEATURES].to_numpy(np.float32),
        y[valid].to_numpy(np.float64),
    )
    pred = np.full(len(frame), np.nan)
    pred[ready.to_numpy()] = model.predict(frame.loc[ready, FEATURES].to_numpy(np.float32))
    frame["width"] = np.clip(pred, 1e-6, None)

    hold = frame.loc[test].copy()
    actual = hold["future"].abs().to_numpy()
    mu = float(y[train].mean())
    rows = []
    for name, column in (
        ("train_mean", None),
        ("atr_x_sqrt3", "atr3"),
        ("ewma_abs_x_sqrt3", "ewm3"),
        ("catboost", "width"),
    ):
        guess = np.full(len(hold), mu) if column is None else hold[column].to_numpy()
        base_line = np.full(len(actual), mu)
        rows.append({"model": name, "r2_vs_train_mean": r2(actual, guess, base_line)})
    scores = pd.DataFrame(rows)
    scores.to_csv(OUT / "scores.csv", index=False)

    # One account: risk 10_000 dollars if the move equals the width.
    examples = []
    for cost in COSTS:
        for source, column in (("atr", "atr3"), ("model", "width")):
            w = hold[column].to_numpy()
            trade = w >= cost
            notional = np.where(trade, RISK / w, 0.0)
            examples.append(
                {
                    "source": source,
                    "cost_bp": cost * 1e4,
                    "hours": int(len(hold)),
                    "skipped": int((~trade).sum()),
                    "skip_share": float((~trade).mean()),
                    "median_notional": float(np.median(notional[trade])) if trade.any() else 0.0,
                    "median_width_%": float(np.median(w[trade]) * 100) if trade.any() else 0.0,
                }
            )
    sizing = pd.DataFrame(examples)
    sizing.to_csv(OUT / "sizing.csv", index=False)

    # A single test hour near the median model width, for the explanation.
    mid = hold["width"].median()
    sample = hold.iloc[(hold["width"] - mid).abs().argmin()]
    demo = {
        "time": str(sample["time"]),
        "asset": str(sample["asset"]),
        "atr3_%": float(sample["atr3"] * 100),
        "model_width_%": float(sample["width"] * 100),
        "realized_abs_%": float(abs(sample["future"]) * 100),
        "notional_at_10k_risk_model": float(RISK / sample["width"]),
        "notional_at_10k_risk_atr": float(RISK / sample["atr3"]),
        "fee_4bp_on_model_notional": float(RISK / sample["width"] * 0.0004),
        "params": model.best_params_,  # type: ignore[attr-defined]
        "trees": int(model.tree_count_),
        "test_from": str(hold["time"].min()),
        "test_to": str(hold["time"].max()),
    }
    (OUT / "demo.json").write_text(json.dumps(demo, indent=1), encoding="utf-8")
    print(scores.round(4).to_string(index=False))
    print(sizing.round(2).to_string(index=False))
    print(json.dumps(demo, indent=1))


if __name__ == "__main__":
    main()

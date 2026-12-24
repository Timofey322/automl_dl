"""Backtest on the year excluded from training.

Hyperparameters and the trade threshold stay as chosen on the validation
half-year. Nothing is refit on the test year. The book is 1x: at each
non-overlapping 3-hour step, capital is split across the assets that have
a signal.

Usage (PYTHONPATH=scripts):
    python scripts/backtest_unseen.py
"""

from __future__ import annotations

import json
from pathlib import Path

import atr_catboost as ac
import next3_dl as base
import numpy as np
import pandas as pd
import quantile_features as qf
from sklearn.metrics import log_loss

OUT = Path("reports/backtest_unseen")
COSTS = (0.0, 0.0004, 0.0010)


def offline(frame: pd.DataFrame, proba: np.ndarray, name: str) -> dict[str, float]:
    y = frame["label"].to_numpy()
    encoded = np.where(y < 0, 0, np.where(y > 0, 2, 1))
    pred = proba.argmax(axis=1)
    side = np.where(pred == 0, -1, np.where(pred == 2, 1, 0))
    traded = side != 0
    future = frame["future"].to_numpy()
    covered = (future >= frame["q10"].to_numpy()) & (future <= frame["q90"].to_numpy())
    width = np.abs(future)
    vol_hat = frame["vol_hat"].to_numpy()
    sse_model = np.sum((vol_hat - width) ** 2)
    sse_base = np.sum((width - width.mean()) ** 2)
    return {
        "model": name,
        "rows": int(len(frame)),
        "logloss": float(log_loss(encoded, proba)),
        "accuracy": float((pred == encoded).mean()),
        "flat_share": float((y == 0).mean()),
        "direction_when_trading": float((np.sign(future[traded]) == side[traded]).mean())
        if traded.any()
        else np.nan,
        "q10_q90_coverage": float(covered.mean()),
        "vol_r2": float(1 - sse_model / sse_base),
    }


def book(frame: pd.DataFrame, side: np.ndarray, cost: float) -> pd.DataFrame:
    """One row per 3-hour step. Return is the mean of active asset returns."""
    work = frame[["time", "t", "asset", "future"]].copy()
    work["side"] = side
    work = work[work["t"] % ac.HORIZON == 0]
    rows = []
    for t, group in work.groupby("t", sort=True):
        active = group[group["side"] != 0]
        gross = 0.0 if active.empty else float((active["side"] * active["future"]).mean())
        paid = 0.0 if active.empty else cost
        rows.append(
            {
                "t": int(t),
                "time": group["time"].iloc[0],
                "n_assets": int(len(active)),
                "gross": gross,
                "net": gross - paid,
            }
        )
    return pd.DataFrame(rows)


def business(path: pd.DataFrame, cost: float, model: str) -> dict[str, float]:
    ret = path["net"].to_numpy()
    equity = np.cumsum(ret)
    peak = np.maximum.accumulate(equity)
    drawdown = equity - peak
    trades = path.loc[path["n_assets"] > 0, "net"]
    wins = trades[trades > 0].sum()
    losses = trades[trades < 0].sum()
    per_year = 365 * 24 / ac.HORIZON
    return {
        "model": model,
        "cost_bp": cost * 1e4,
        "periods": int(len(path)),
        "periods_in_market": int((path["n_assets"] > 0).sum()),
        "time_in_market": float((path["n_assets"] > 0).mean()),
        "asset_entries": int(path["n_assets"].sum()),
        "mean_period_bp": float(ret.mean() * 1e4),
        "total_return_%": float(equity[-1] * 100),
        "max_drawdown_%": float(drawdown.min() * 100),
        "hit_rate": float((trades > 0).mean()) if len(trades) else np.nan,
        "profit_factor": float(wins / abs(losses)) if losses < 0 else np.nan,
        "sharpe": float(ret.mean() / ret.std() * np.sqrt(per_year)) if ret.std() > 0 else np.nan,
    }


def by_asset(frame: pd.DataFrame, side: np.ndarray, cost: float, model: str) -> pd.DataFrame:
    work = frame[["asset", "t", "future"]].copy()
    work["side"] = side
    work = work[(work["t"] % ac.HORIZON == 0) & (work["side"] != 0)]
    rows = []
    for asset, group in work.groupby("asset"):
        pnl = group["side"].to_numpy() * group["future"].to_numpy() - cost
        rows.append(
            {
                "model": model,
                "asset": asset,
                "trades": int(len(group)),
                "mean_bp": float(pnl.mean() * 1e4),
                "total_%": float(pnl.sum() * 100),
                "hit_rate": float((pnl > 0).mean()),
            }
        )
    return pd.DataFrame(rows)


def forecasts(frame: pd.DataFrame, masks: dict[str, np.ndarray]) -> pd.DataFrame:
    path = Path("reports/quantile_features/native_params.json")
    saved = json.loads(path.read_text(encoding="utf-8"))
    ready = np.isfinite(frame[qf.NATIVE_FEATURES]).all(axis=1) & frame["future"].notna()
    train = masks["train"] & ready.to_numpy()
    valid = masks["val"] & ready.to_numpy()
    x_train = frame.loc[train, qf.NATIVE_FEATURES].to_numpy(np.float32)
    x_valid = frame.loc[valid, qf.NATIVE_FEATURES].to_numpy(np.float32)
    y_train = frame.loc[train, "future"].to_numpy(np.float64)
    y_valid = frame.loc[valid, "future"].to_numpy(np.float64)
    known = ready.to_numpy()
    x_all = frame.loc[known, qf.NATIVE_FEATURES].to_numpy(np.float32)
    out = frame.copy()
    vol_model = qf.fit_regressor(saved, x_train, np.abs(y_train), x_valid, np.abs(y_valid), "RMSE")
    out.loc[known, "vol_hat"] = vol_model.predict(x_all)
    for alpha in qf.QUANTILES:
        model = qf.fit_regressor(
            saved, x_train, y_train, x_valid, y_valid, f"Quantile:alpha={alpha}"
        )
        out.loc[known, f"q{int(alpha * 100)}"] = model.predict(x_all)
    out["q_width"] = out["q90"] - out["q10"]
    return out


def run() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    data = base.load()
    frame = ac.attach_forecasts(ac.market_frame(data), ac.regression_forecasts(data))
    masks = ac.split_of(data)
    frame = forecasts(frame, masks)
    usable = frame["label"].notna() & np.isfinite(frame[qf.ALL_FEATURES]).all(axis=1)
    parts = {
        split: ac.xy(frame.loc[masks[split] & usable.to_numpy()], qf.ALL_FEATURES)
        for split in ("train", "val", "test")
    }
    summary = json.loads(Path("reports/quantile_features/summary.json").read_text(encoding="utf-8"))
    cat = ac.fit_model(
        summary["catboost"], parts["train"], parts["val"], early=True, iterations=ac.TREE_CAP
    )
    mlp, x_mean, x_std = qf.fit_mlp(summary["mlp"], parts["train"], parts["val"])
    val_frame = frame.loc[masks["val"] & usable.to_numpy()].reset_index(drop=True)
    test_frame = frame.loc[masks["test"] & usable.to_numpy()].reset_index(drop=True)
    test_from = str(test_frame["time"].min())
    test_to = str(test_frame["time"].max())

    offline_rows = []
    business_rows = []
    asset_rows = []
    curves = []
    for name, model_proba in (
        ("catboost", lambda x: cat.predict_proba(x)),
        ("mlp", lambda x: qf.mlp_proba(mlp, x_mean, x_std, x)),
    ):
        proba_val = model_proba(parts["val"][0])
        proba_test = model_proba(parts["test"][0])
        tau = ac.choose_tau(
            proba_val, val_frame["future"].to_numpy(), val_frame["t"].to_numpy() % ac.HORIZON
        )
        side = ac.sides(proba_test, tau)
        offline_rows.append({**offline(test_frame, proba_test, name), "tau": tau})
        for cost in COSTS:
            path = book(test_frame, side, cost)
            business_rows.append(business(path, cost, name))
            asset_rows.append(by_asset(test_frame, side, cost, name))
            if cost == 0.0004:
                path["model"] = name
                curves.append(path)
    pd.DataFrame(offline_rows).to_csv(OUT / "offline.csv", index=False)
    pd.DataFrame(business_rows).to_csv(OUT / "business.csv", index=False)
    pd.concat(asset_rows, ignore_index=True).to_csv(OUT / "by_asset.csv", index=False)
    meta = {"test_from": test_from, "test_to": test_to, "trained_through": "validation half-year"}
    (OUT / "window.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    plot(curves)
    print("window", test_from, test_to)
    print(pd.DataFrame(offline_rows).round(4).to_string(index=False))
    print(pd.DataFrame(business_rows).round(3).to_string(index=False))


def plot(curves: list[pd.DataFrame]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(10, 4))
    for path in curves:
        equity = path["net"].cumsum() * 100
        ax.plot(pd.to_datetime(path["time"]), equity, label=path["model"].iloc[0])
    ax.axhline(0, color="k", lw=0.8)
    ax.set(ylabel="доходность счёта 1x, %", title="Тестовый год, комиссия 4 bp")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "equity.png", dpi=120)
    plt.close(fig)


if __name__ == "__main__":
    run()

"""Does the Forex Factory calendar change the three-hour width?

Same CatBoost hyperparameters as ``reports/width_model``. Two feature sets:
price formulas only, and those formulas plus the four USD high-impact channels.
A fifth column is 1 when a high-impact USD release is scheduled inside the next
three hours. That flag is known when the bar closes.

Usage (PYTHONPATH=scripts):
    python scripts/width_news.py
"""

from __future__ import annotations

import json
from pathlib import Path

import atr_catboost as ac
import forexfactory as ff
import next3_dl as base
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor

OUT = Path("reports/width_news")
EVENTS = Path("data/raw/forexfactory/events.parquet")
PARAMS = {"depth": 6, "lr": 0.026791805585136483, "l2": 0.4938278924278542}
NEWS = list(ff.CHANNELS) + ["usd_high_next3"]


def log(message: str) -> None:
    import time

    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def r2(y: np.ndarray, pred: np.ndarray, baseline: np.ndarray) -> float:
    denom = np.sum((y - baseline) ** 2)
    return float(1 - np.sum((y - pred) ** 2) / denom)


def next3_flag(index: pd.DatetimeIndex, events: pd.DataFrame) -> np.ndarray:
    """1 when a high-impact USD release falls in (bar close, bar close + 3h]."""
    usd = events[(events["currency"] == "USD") & (events["impact"] == "high")]
    event_ns = np.sort(ff.as_nanos(pd.DatetimeIndex(pd.to_datetime(usd["time"], utc=True))))
    closes = ff.as_nanos(index + pd.Timedelta(hours=1))
    horizon = closes + 3 * 3_600_000_000_000
    nxt = np.searchsorted(event_ns, closes, side="right")
    ok = nxt < len(event_ns)
    flag = np.zeros(len(index), dtype=np.float64)
    flag[ok] = (event_ns[nxt[ok]] <= horizon[ok]).astype(np.float64)
    return flag


def attach(frame: pd.DataFrame, events: pd.DataFrame) -> pd.DataFrame:
    clock = pd.DatetimeIndex(pd.to_datetime(frame["time"].drop_duplicates(), utc=True))
    clock = clock.sort_values()
    news = pd.DataFrame(
        ff.hourly_channels(clock, events), index=clock, columns=list(ff.CHANNELS)
    )
    news["usd_high_next3"] = next3_flag(clock, events)
    out = frame.merge(news, left_on="time", right_index=True, how="left")
    return out


def fit(train_x, train_y, valid_x, valid_y) -> CatBoostRegressor:
    model = CatBoostRegressor(
        loss_function="RMSE",
        iterations=600,
        learning_rate=PARAMS["lr"],
        depth=PARAMS["depth"],
        l2_leaf_reg=PARAMS["l2"],
        early_stopping_rounds=40,
        random_seed=0,
        verbose=False,
        allow_writing_files=False,
        thread_count=-1,
    )
    model.fit(train_x, train_y, eval_set=(valid_x, valid_y))
    return model


def main() -> None:
    if not EVENTS.exists():
        raise SystemExit("missing data/raw/forexfactory/events.parquet")
    OUT.mkdir(parents=True, exist_ok=True)
    data = base.load()
    events = pd.read_parquet(EVENTS)
    frame = attach(ac.market_frame(data), events)
    masks = ac.split_of(data)
    y = frame["future"].abs()
    ready = y.notna() & np.isfinite(frame[ac.PRICE_FEATURES + NEWS]).all(axis=1)
    train = masks["train"] & ready.to_numpy()
    valid = masks["val"] & ready.to_numpy()
    test = masks["test"] & ready.to_numpy()
    y_train = y[train].to_numpy(np.float64)
    mu = float(y_train.mean())
    rows = []
    pred_test: dict[str, np.ndarray] = {}
    pred_valid: dict[str, np.ndarray] = {}
    sets = {
        "price": ac.PRICE_FEATURES,
        "price_news": ac.PRICE_FEATURES + NEWS,
    }
    for name, columns in sets.items():
        model = fit(
            frame.loc[train, columns].to_numpy(np.float32),
            y_train,
            frame.loc[valid, columns].to_numpy(np.float32),
            y[valid].to_numpy(np.float64),
        )
        pred = model.predict(frame.loc[test, columns].to_numpy(np.float32))
        valid_pred = np.asarray(model.predict(frame.loc[valid, columns]), dtype=np.float64)
        pred_test[name] = np.asarray(pred, dtype=np.float64)
        pred_valid[name] = valid_pred
        actual = y[test].to_numpy(np.float64)
        base_line = np.full(len(actual), mu)
        flag = frame.loc[test, "usd_high_next3"].to_numpy() == 1.0
        release_r2 = np.nan
        if flag.any():
            release_r2 = r2(actual[flag], pred[flag], base_line[flag])
        rows.append(
            {
                "model": name,
                "trees": int(model.tree_count_),
                "r2_test": r2(actual, pred, base_line),
                "r2_test_release": release_r2,
                "r2_test_quiet": r2(actual[~flag], pred[~flag], base_line[~flag]),
                "val_rmse": float(np.sqrt(np.mean((valid_pred - y[valid]) ** 2))),
            }
        )
        log(f"{name} trees {model.tree_count_} test R2 {rows[-1]['r2_test']:+.4f}")

    actual = y[test].to_numpy(np.float64)
    base_line = np.full(len(actual), mu)
    flag = frame.loc[test, "usd_high_next3"].to_numpy() == 1.0
    mixed = pred_test["price"].copy()
    mixed[flag] = pred_test["price_news"][flag]
    vflag = frame.loc[valid, "usd_high_next3"].to_numpy() == 1.0
    mixed_valid = pred_valid["price"].copy()
    mixed_valid[vflag] = pred_valid["price_news"][vflag]
    rows.append(
        {
            "model": "news_only_on_release",
            "trees": 0,
            "r2_test": r2(actual, mixed, base_line),
            "r2_test_release": r2(actual[flag], mixed[flag], base_line[flag]),
            "r2_test_quiet": r2(actual[~flag], mixed[~flag], base_line[~flag]),
            "val_rmse": float(np.sqrt(np.mean((mixed_valid - y[valid]) ** 2))),
        }
    )

    hold = frame.loc[test]
    actual = y[test].to_numpy()
    flag = hold["usd_high_next3"].to_numpy() == 1.0
    summary = {
        "test_hours": int(flag.size),
        "release_hours": int(flag.sum()),
        "mean_abs_release": float(actual[flag].mean()),
        "mean_abs_quiet": float(actual[~flag].mean()),
        "params": PARAMS,
    }
    pd.DataFrame(rows).to_csv(OUT / "scores.csv", index=False)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(pd.DataFrame(rows).round(4).to_string(index=False))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()

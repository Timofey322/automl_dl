"""Meta-labeling: a model decides which candidate trades to take.

The trade logic is a placeholder control. Every hour each asset gets a candidate with
a random side (fixed seed), symmetric barriers at ``BARRIER_K * sigma_1h * sqrt(H)``
and a horizon of ``H`` hours, executed on the minute close path. Features end at the
hour close and the entry fills one minute later, so the bid-ask bounce of the last
minute cannot be traded. With random sides
the gross win rate is 50%, so a filter that adds PnL out of sample has found
directional information in the price paths.

Only close prices are used. Filters:

* ``none`` takes every candidate (one position per asset at a time);
* ``hgb`` is gradient boosting on summary returns of the minute and hourly paths;
* ``dl`` encodes the raw minute and hourly returns of the traded asset and of all
  four assets with two patch transformers, plus trade parameters and context.

Hyperparameters are tuned by log-loss skill of P(win) on inner folds; the probability
threshold for taking a trade is calibrated afterwards per asset by inner PnL, so the
cost and minimum-trades sensitivity is exact.

Usage:
    python scripts/meta_filter.py run --model dl --period 2025-26
    python scripts/meta_filter.py analyze
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from bakeoff_v2 import (
    ASSETS,
    COST,
    COSTS,
    EMBARGO,
    INNER_DAYS,
    INNER_FOLDS,
    MIN_TRADES,
    MIN_TRADES_GRID,
    OUTER_WINDOWS,
    PERIODS,
    TEST_DAYS,
    TRAIN_YEARS,
    log,
)

from automl_dl import backtest as bt

HORIZON_H = 24
BARRIER_K = 1.0
SIDE_SEED = 20261205
THRESHOLDS = (0.0, 0.50, 0.51, 0.52, 0.53, 0.54, 0.56, 0.58, 0.60, 0.63, 0.66, 0.70)
MINUTE_WINDOWS = (120, 240, 480)
HOUR_WINDOWS = (72, 168, 336)
MINUTE_PATCH = 10
HOUR_PATCH = 4
WARMUP_HOURS = max(HOUR_WINDOWS) + 168
TRIALS = int(os.environ.get("META_TRIALS", "25"))
SEEDS = (0, 1, 2)
VAL_FRACTION = 0.1
MAX_STEPS = 20_000
EVAL_EVERY = 50
PATIENCE = 8
VAL_SAMPLE = 16_384
LR_WARMUP = 100
ENTRY_DELAY_MIN = 1
HOURS_PER_YEAR = 24 * 365
FILTERS = ("hgb", "dl")
OUT = Path(os.environ.get("META_OUT", "artifacts/meta_filter"))
REPORT = Path("reports/meta_filter")
MINUTE_LAGS = (5, 15, 30, 60, 120, 240)
HOUR_LAGS = (4, 12, 24, 72, 168)


# ---------------------------------------------------------------- data


@dataclass
class Data:
    hours: pd.DatetimeIndex  # close time of every hour
    n: int  # hours per asset; candidate row = asset * n + hour
    minute_z: np.ndarray  # [minutes, assets] normalised minute returns
    hour_z: np.ndarray  # [hours, assets] normalised hourly returns
    minute_pos: np.ndarray  # [hours] minute row whose close is the hour close
    side: np.ndarray  # [rows] +1 long, -1 short
    ret: np.ndarray  # [rows] log price change entry -> exit (long earns it)
    offset: np.ndarray  # [rows] hours until the position is free again
    label: np.ndarray  # [rows] 1 if side * ret > 0
    valid: np.ndarray  # [rows]
    static: np.ndarray  # [rows, S] trade parameters and context
    tabular: np.ndarray  # [rows, F] summary features for HGB


def _ewm_std(values: np.ndarray, span: int) -> np.ndarray:
    return pd.DataFrame(values).ewm(span=span, min_periods=span).std().to_numpy()


def load_data() -> Data:
    closes = []
    index = None
    for asset in ASSETS:
        series = pd.read_parquet(f"data/raw/{asset}-USDT/1m.parquet", columns=["close"])["close"]
        series.index = pd.to_datetime(series.index, utc=True)
        if index is None:
            index = series.index
        closes.append(series.reindex(index).ffill().to_numpy(np.float64))
    assert index is not None
    close = np.stack(closes, axis=1)
    log_close = np.log(close)
    minute_ret = np.vstack([np.zeros((1, len(ASSETS))), np.diff(log_close, axis=0)])
    minute_sigma = _ewm_std(minute_ret, 1440)
    minute_z = np.clip(np.nan_to_num(minute_ret / minute_sigma), -8, 8).astype(np.float32)

    minute_pos = np.flatnonzero(index.minute == 59)
    hours = pd.DatetimeIndex(index[minute_pos] + pd.Timedelta(minutes=1))
    n = len(hours)
    hour_log = log_close[minute_pos]
    hour_ret = np.vstack([np.zeros((1, len(ASSETS))), np.diff(hour_log, axis=0)])
    sigma_24 = _ewm_std(hour_ret, 24)
    sigma_168 = _ewm_std(hour_ret, 168)
    hour_z = np.clip(np.nan_to_num(hour_ret / sigma_168), -8, 8).astype(np.float32)
    width = BARRIER_K * sigma_24 * np.sqrt(HORIZON_H)

    rng = np.random.default_rng(SIDE_SEED)
    side = rng.choice(np.array([-1, 1]), size=len(ASSETS) * n)
    ret = np.full(len(ASSETS) * n, np.nan)
    offset_min = np.zeros(len(ASSETS) * n, dtype=np.int64)
    for a in range(len(ASSETS)):
        r, o = bt.path_trade_outcomes(
            close[:, a], minute_pos + ENTRY_DELAY_MIN, width[:, a], HORIZON_H * 60
        )
        ret[a * n : (a + 1) * n] = r
        offset_min[a * n : (a + 1) * n] = o
    offset = np.maximum(1, np.ceil(offset_min / 60)).astype(np.int64)

    hour_of_day = hours.hour.to_numpy()
    dow = hours.dayofweek.to_numpy()
    calendar = np.stack(
        [
            np.sin(2 * np.pi * hour_of_day / 24),
            np.cos(2 * np.pi * hour_of_day / 24),
            np.sin(2 * np.pi * dow / 7),
            np.cos(2 * np.pi * dow / 7),
        ],
        axis=1,
    )
    market_log = log_close.mean(axis=1)
    statics, tabulars = [], []
    for a in range(len(ASSETS)):
        s_side = side[a * n : (a + 1) * n].astype(np.float64)
        minute_level = minute_sigma[minute_pos, a] * np.sqrt(60) / sigma_24[:, a]
        onehot = np.zeros((n, len(ASSETS)))
        onehot[:, a] = 1.0
        static = np.column_stack(
            [
                s_side,
                np.log(sigma_24[:, a]),
                sigma_24[:, a] / sigma_168[:, a],
                minute_level,
                calendar,
                onehot,
            ]
        )
        columns = []
        for series, sigma in ((log_close[:, a], minute_sigma[:, a]), (market_log, None)):
            for lag in MINUTE_LAGS:
                change = series[minute_pos] - series[minute_pos - lag]
                scale = (sigma if sigma is not None else minute_sigma.mean(axis=1))[minute_pos]
                columns.append(change / (scale * np.sqrt(lag)))
        for lag in MINUTE_LAGS:
            change = log_close[minute_pos, 0] - log_close[minute_pos - lag, 0]
            columns.append(change / (minute_sigma[minute_pos, 0] * np.sqrt(lag)))
        for col in (a, None, 0):
            series = hour_log[:, col] if col is not None else hour_log.mean(axis=1)
            scale = sigma_168[:, col] if col is not None else sigma_168.mean(axis=1)
            for lag in HOUR_LAGS:
                change = np.full(n, np.nan)
                change[lag:] = series[lag:] - series[:-lag]
                columns.append(change / (scale * np.sqrt(lag)))
        paths = np.column_stack(columns)
        tabulars.append(np.column_stack([static, paths, paths * s_side[:, None]]))
        statics.append(static)
    static_all = np.vstack(statics)
    tabular_all = np.vstack(tabulars)

    hour_ok = np.zeros(n, dtype=bool)
    hour_ok[WARMUP_HOURS:] = True
    hour_ok &= minute_pos >= max(MINUTE_WINDOWS) + max(MINUTE_LAGS)
    valid = (
        np.tile(hour_ok, len(ASSETS))
        & np.isfinite(ret)
        & np.isfinite(static_all).all(axis=1)
        & np.isfinite(tabular_all).all(axis=1)
    )
    label = (side * ret > 0).astype(np.float64)
    label[~valid] = np.nan
    return Data(
        hours=hours,
        n=n,
        minute_z=minute_z,
        hour_z=hour_z,
        minute_pos=minute_pos.astype(np.int64),
        side=side.astype(np.int64),
        ret=ret,
        offset=offset,
        label=label,
        valid=valid,
        static=np.nan_to_num(static_all).astype(np.float32),
        tabular=np.nan_to_num(tabular_all),
    )


def outer_windows(data: Data, test_end: str) -> list[tuple[int, int]]:
    end = min(data.hours[-1], pd.Timestamp(test_end, tz="UTC"))
    start = end - pd.Timedelta(days=TEST_DAYS)
    edges = [start + i * (end - start) / OUTER_WINDOWS for i in range(OUTER_WINDOWS + 1)]
    positions = [int(data.hours.searchsorted(edge)) for edge in edges]
    positions[-1] = int(data.hours.searchsorted(end, side="right"))
    return [(positions[i], positions[i + 1]) for i in range(OUTER_WINDOWS)]


def inner_folds(outer_start: int) -> list[tuple[int, int]]:
    hours = INNER_DAYS * 24
    return [
        (outer_start - EMBARGO - i * hours, outer_start - EMBARGO - (i - 1) * hours)
        for i in range(INNER_FOLDS, 0, -1)
    ]


def rows_between(data: Data, first: int, stop: int) -> np.ndarray:
    local = np.arange(max(first, 0), stop)
    rows = np.concatenate([a * data.n + local for a in range(len(ASSETS))])
    return rows[data.valid[rows]]


def train_rows(
    data: Data, start: int, years: int, early_stop: bool
) -> tuple[np.ndarray, np.ndarray | None]:
    stop = start - EMBARGO
    first = 0 if years == 0 else max(0, stop - years * HOURS_PER_YEAR)
    if not early_stop:
        return rows_between(data, first, stop), None
    val_start = stop - int((stop - first) * VAL_FRACTION)
    return rows_between(data, first, val_start - EMBARGO), rows_between(data, val_start, stop)


# ---------------------------------------------------------------- models


def suggest(trial: Any, model: str) -> dict[str, Any]:
    params: dict[str, Any] = {"train_years": trial.suggest_categorical("train_years", TRAIN_YEARS)}
    if model == "hgb":
        params.update(
            lr=trial.suggest_float("lr", 0.01, 0.3, log=True),
            leaves=trial.suggest_int("leaves", 4, 128, log=True),
            min_leaf=trial.suggest_int("min_leaf", 50, 5000, log=True),
            l2=trial.suggest_float("l2", 1e-4, 10.0, log=True),
            max_features=trial.suggest_float("max_features", 0.3, 1.0),
        )
    else:
        params.update(
            minute_window=trial.suggest_categorical("minute_window", MINUTE_WINDOWS),
            hour_window=trial.suggest_categorical("hour_window", HOUR_WINDOWS),
            d_model=trial.suggest_categorical("d_model", [32, 64, 128]),
            heads=trial.suggest_categorical("heads", [2, 4]),
            layers=trial.suggest_int("layers", 1, 3),
            dropout=trial.suggest_float("dropout", 0.0, 0.4),
            lr=trial.suggest_float("lr", 1e-4, 3e-3, log=True),
            weight_decay=trial.suggest_float("weight_decay", 1e-5, 1e-1, log=True),
            batch=trial.suggest_categorical("batch", [256, 512, 1024]),
            align=trial.suggest_categorical("align", [False, True]),
        )
    return params


def fit_predict(
    model: str, params: dict[str, Any], data: Data, start: int, pred: np.ndarray, seed: int = 0
) -> tuple[np.ndarray, dict[str, Any]]:
    train, val = train_rows(data, start, params["train_years"], early_stop=True)
    assert val is not None
    if model == "hgb":
        from sklearn.ensemble import HistGradientBoostingClassifier

        clf = HistGradientBoostingClassifier(
            learning_rate=params["lr"],
            max_leaf_nodes=params["leaves"],
            min_samples_leaf=params["min_leaf"],
            l2_regularization=params["l2"],
            max_features=params["max_features"],
            max_iter=5000,
            early_stopping=True,
            n_iter_no_change=50,
            random_state=seed,
        )
        clf.fit(
            data.tabular[train],
            data.label[train],
            X_val=data.tabular[val],
            y_val=data.label[val],
        )
        prob = clf.predict_proba(data.tabular[pred])[:, 1]
        return prob, {"n_train": int(len(train)), "iters": int(clf.n_iter_)}
    return _deep(params, data, train, val, pred, seed)


class _PatchEncoder:
    """Built lazily so that importing this module does not import torch."""

    @staticmethod
    def make(channels: int, length: int, patch: int, params: dict[str, Any]) -> Any:
        import torch
        from torch import nn

        d = params["d_model"]

        class Encoder(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.proj = nn.Conv1d(channels, d, patch, stride=patch)
                self.pos = nn.Parameter(torch.randn(1, length // patch, d) * 0.02)
                layer = nn.TransformerEncoderLayer(
                    d, params["heads"], 2 * d, params["dropout"], batch_first=True, norm_first=True
                )
                self.encoder = nn.TransformerEncoder(layer, params["layers"])
                self.norm = nn.LayerNorm(d)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                tokens = self.proj(x.transpose(1, 2)).transpose(1, 2) + self.pos
                return self.norm(self.encoder(tokens)).mean(dim=1)

        return Encoder()


def _deep(
    params: dict[str, Any],
    data: Data,
    train: np.ndarray,
    val: np.ndarray,
    pred: np.ndarray,
    seed: int,
) -> tuple[np.ndarray, dict[str, Any]]:
    import torch
    from torch import nn

    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    d = params["d_model"]
    wm, wh = params["minute_window"], params["hour_window"]
    channels = 1 + len(ASSETS)
    minute_z = torch.from_numpy(data.minute_z).to(device)
    hour_z = torch.from_numpy(data.hour_z).to(device)
    minute_pos = torch.from_numpy(data.minute_pos).to(device)
    static = torch.from_numpy(data.static).to(device)
    label = torch.from_numpy(np.nan_to_num(data.label).astype(np.float32)).to(device)
    m_off = torch.arange(-wm + 1, 1, device=device)
    h_off = torch.arange(-wh + 1, 1, device=device)

    class Net(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.minute = _PatchEncoder.make(channels, wm, MINUTE_PATCH, params)
            self.hour = _PatchEncoder.make(channels, wh, HOUR_PATCH, params)
            self.static = nn.Sequential(nn.Linear(static.shape[1], d), nn.GELU())
            self.head = nn.Sequential(
                nn.Linear(3 * d, d), nn.GELU(), nn.Dropout(params["dropout"]), nn.Linear(d, 1)
            )

        def forward(self, rows: torch.Tensor) -> torch.Tensor:
            asset = rows // data.n
            hour = rows % data.n
            mins = minute_z[minute_pos[hour][:, None] + m_off]
            hrs = hour_z[hour[:, None] + h_off]
            own_m = mins.gather(2, asset[:, None, None].expand(-1, wm, 1))
            own_h = hrs.gather(2, asset[:, None, None].expand(-1, wh, 1))
            mins = torch.cat([own_m, mins], dim=2)
            hrs = torch.cat([own_h, hrs], dim=2)
            if params["align"]:
                side = static[rows, :1]
                mins = mins * side[:, :, None]
                hrs = hrs * side[:, :, None]
            z = torch.cat([self.minute(mins), self.hour(hrs), self.static(static[rows])], dim=1)
            return self.head(z).squeeze(-1)

    net = Net().to(device)
    optim = torch.optim.AdamW(
        net.parameters(), lr=params["lr"], weight_decay=params["weight_decay"]
    )
    sched = torch.optim.lr_scheduler.LambdaLR(optim, lambda s: min(1.0, (s + 1) / LR_WARMUP))
    loss_fn = nn.BCEWithLogitsLoss()
    rng = np.random.default_rng(seed)
    train_t = torch.from_numpy(train).to(device)
    val_rows = val if len(val) <= VAL_SAMPLE else np.sort(rng.choice(val, VAL_SAMPLE, False))
    val_t = torch.from_numpy(val_rows).to(device)
    gen = torch.Generator(device=device).manual_seed(seed)
    amp = device.type == "cuda"

    def logits_of(rows: torch.Tensor) -> torch.Tensor:
        out = []
        with torch.no_grad(), torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
            for chunk in rows.split(8192):
                out.append(net(chunk).float())
        return torch.cat(out)

    best_loss, best_state, best_step, bad = np.inf, None, 0, 0
    for step in range(1, MAX_STEPS + 1):
        net.train()
        batch = train_t[
            torch.randint(len(train_t), (params["batch"],), device=device, generator=gen)
        ]
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
            loss = loss_fn(net(batch).float(), label[batch])
        optim.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        optim.step()
        sched.step()
        if step % EVAL_EVERY == 0:
            net.eval()
            val_loss = float(loss_fn(logits_of(val_t), label[val_t]))
            if val_loss < best_loss - 1e-5:
                best_loss, best_step, bad = val_loss, step, 0
                best_state = copy.deepcopy(net.state_dict())
            else:
                bad += 1
                if bad >= PATIENCE:
                    break
    if best_state is not None:
        net.load_state_dict(best_state)
    net.eval()
    prob = torch.sigmoid(logits_of(torch.from_numpy(pred).to(device))).cpu().numpy()
    return prob.astype(np.float64), {"n_train": int(len(train)), "steps": best_step}


def log_loss_skill(prob: np.ndarray, label: np.ndarray, prior: float) -> float:
    p = np.clip(prob, 1e-6, 1 - 1e-6)
    ll = -np.mean(label * np.log(p) + (1 - label) * np.log(1 - p))
    ll0 = -np.mean(label * np.log(prior) + (1 - label) * np.log(1 - prior))
    return float(1 - ll / ll0)


def prior_of(data: Data, params: dict[str, Any], start: int) -> float:
    rows, _ = train_rows(data, start, params["train_years"], early_stop=False)
    return float(np.clip(data.label[rows].mean(), 1e-3, 1 - 1e-3))


# ---------------------------------------------------------------- search


def params_from(model: str, raw: dict[str, Any]) -> dict[str, Any]:
    import optuna

    trial = optuna.trial.FixedTrial(raw)
    return suggest(trial, model)


def run_model(model: str, period: str) -> None:
    import optuna

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    out = OUT / period / model
    out.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    data = load_data()
    windows = outer_windows(data, PERIODS[period])
    log(f"{model} {period}: test {data.hours[windows[0][0]]} .. {data.hours[windows[-1][1] - 1]}")
    folds = inner_folds(windows[0][0])

    def objective(trial: Any) -> float:
        began = time.perf_counter()
        params = suggest(trial, model)
        skills, probs, rows_all, infos = [], [], [], []
        for start, stop in folds:
            rows = rows_between(data, start, stop)
            prob, info = fit_predict(model, params, data, start, rows)
            skills.append(log_loss_skill(prob, data.label[rows], prior_of(data, params, start)))
            probs.append(prob)
            rows_all.append(rows)
            infos.append(info)
        np.savez_compressed(
            out / f"oof_t{trial.number:02d}.npz",
            prob=np.concatenate(probs),
            rows=np.concatenate(rows_all),
            fold=np.concatenate([np.full(len(r), i) for i, r in enumerate(rows_all)]),
        )
        value = float(np.mean(skills))
        trial.set_user_attr("seconds", time.perf_counter() - began)
        log(
            f"{model} t{trial.number:02d} skill={value:+.4f} "
            f"folds={np.round(skills, 4).tolist()} {time.perf_counter() - began:.0f}s "
            f"{infos[-1]} {params}"
        )
        return value

    study = optuna.create_study(
        direction="maximize", sampler=optuna.samplers.TPESampler(seed=0, n_startup_trials=8)
    )
    study.optimize(objective, n_trials=TRIALS)
    pd.DataFrame(
        [
            {"trial": t.number, "skill": t.value, "seconds": t.user_attrs["seconds"], **t.params}
            for t in study.trials
        ]
    ).to_csv(out / "trials.csv", index=False)
    best = study.best_trial
    params = params_from(model, best.params)
    (out / f"oof_t{best.number:02d}.npz").replace(out / "oof_best.npz")
    for path in out.glob("oof_t*.npz"):
        path.unlink()
    log(f"{model} {period} best t{best.number} skill={best.value:+.4f} {params}")

    frames, window_info = [], []
    for w, (start, stop) in enumerate(windows):
        rows = rows_between(data, start, stop)
        prior = prior_of(data, params, start)
        for seed in SEEDS:
            prob, info = fit_predict(model, params, data, start, rows, seed=seed)
            skill = log_loss_skill(prob, data.label[rows], prior)
            window_info.append({"window": w, "seed": seed, "test_skill": skill, **info})
            log(f"{model} {period} w{w} s{seed} test skill={skill:+.4f} {info}")
            frames.append(pd.DataFrame({"row": rows, "window": w, "seed": seed, "p_win": prob}))
    pd.concat(frames, ignore_index=True).to_parquet(out / "test_predictions.parquet")
    meta = {
        "model": model,
        "period": period,
        "trials": TRIALS,
        "best_trial": best.number,
        "inner_skill": best.value,
        "params": params,
        "windows": window_info,
        "seconds": time.perf_counter() - started,
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=1, default=str), encoding="utf-8")
    log(f"{model} {period} done in {meta['seconds'] / 60:.1f} min")


# ---------------------------------------------------------------- analysis


def trade(
    data: Data, rows: np.ndarray, take: np.ndarray, cost: float
) -> tuple[np.ndarray, np.ndarray]:
    """Rows of one asset in time order; returns entry rows and net log returns."""
    signal = np.where(take, data.side[rows], 0)
    entries, _, rets = bt.simulate(signal, data.ret[rows], -data.ret[rows], data.offset[rows], cost)
    return rows[entries], rets


def calibrate(
    data: Data, rows: np.ndarray, prob: np.ndarray, fold: np.ndarray, cost: float, min_trades: int
) -> dict[str, Any]:
    best: dict[str, Any] = {"threshold": None, "inner_pnl": -np.inf, "trades": 0}
    for threshold in THRESHOLDS:
        total, trades = 0.0, 0
        for f in np.unique(fold):
            sel = fold == f
            order = np.argsort(rows[sel])
            _, rets = trade(data, rows[sel][order], prob[sel][order] >= threshold, cost)
            total += float(rets.sum())
            trades += len(rets)
        if trades >= min_trades and total > best["inner_pnl"]:
            best = {"threshold": threshold, "inner_pnl": total, "trades": trades}
    return best


def evaluate(data: Data, period: str, model: str, cost: float, min_trades: int) -> list[dict]:
    windows = outer_windows(data, PERIODS[period])
    days = pd.date_range(
        data.hours[windows[0][0]].normalize(), data.hours[windows[-1][1] - 1].normalize()
    )
    test_rows = rows_between(data, windows[0][0], windows[-1][1])
    if model == "none":
        preds = pd.DataFrame({"row": test_rows, "seed": 0, "p_win": 1.0})
        oof = None
    else:
        folder = OUT / period / model
        preds = pd.read_parquet(folder / "test_predictions.parquet")
        oof = np.load(folder / "oof_best.npz")
    out = []
    for a, asset in enumerate(ASSETS):
        if oof is None:
            rule = {"threshold": 0.0, "inner_pnl": np.nan, "trades": -1}
        else:
            sel = oof["rows"] // data.n == a
            rule = calibrate(
                data, oof["rows"][sel], oof["prob"][sel], oof["fold"][sel], cost, min_trades
            )
        for seed, group in preds.groupby("seed"):
            group = group[group["row"] // data.n == a].sort_values("row")
            rows = group["row"].to_numpy()
            if rule["threshold"] is None:
                take = np.zeros(len(rows), dtype=bool)
            else:
                take = group["p_win"].to_numpy() >= rule["threshold"]
            entries, rets = trade(data, rows, take, cost)
            times = data.hours[entries % data.n].normalize()
            daily = (
                pd.Series(rets, index=times).groupby(level=0).sum().reindex(days, fill_value=0.0)
            )
            out.append(
                {
                    "period": period,
                    "model": model,
                    "asset": asset,
                    "seed": int(seed),
                    "cost": cost,
                    "min_trades": min_trades,
                    "threshold": rule["threshold"],
                    "log_pnl": float(rets.sum()),
                    "trades": int(len(rets)),
                    "mean_trade_bp": float(rets.mean() * 1e4) if len(rets) else np.nan,
                    "win_rate": float((rets > 0).mean()) if len(rets) else np.nan,
                    "daily": daily,
                }
            )
    return out


def analyze() -> None:
    from sklearn.metrics import roc_auc_score

    data = load_data()
    REPORT.mkdir(parents=True, exist_ok=True)
    models = ["none"] + [
        m for m in FILTERS if all((OUT / p / m / "meta.json").exists() for p in PERIODS)
    ]
    periods = list(PERIODS)
    rows = []
    for period in periods:
        for model in models:
            for cost in COSTS:
                for min_trades in MIN_TRADES_GRID:
                    rows.extend(evaluate(data, period, model, cost, min_trades))
    results = pd.DataFrame(rows)
    daily = results.pop("daily")
    results.to_csv(REPORT / "results_by_seed.csv", index=False)
    keys = ["period", "model", "asset", "cost", "min_trades"]
    by_asset = results.groupby(keys, as_index=False).agg(
        log_pnl=("log_pnl", "mean"),
        trades=("trades", "mean"),
        mean_trade_bp=("mean_trade_bp", "mean"),
        win_rate=("win_rate", "mean"),
        threshold=("threshold", "first"),
    )
    by_asset["return_pct"] = np.expm1(by_asset["log_pnl"]) * 100
    by_asset.to_csv(REPORT / "results_by_asset.csv", index=False)
    portfolio = by_asset.groupby(["period", "model", "cost", "min_trades"], as_index=False).agg(
        log_pnl=("log_pnl", "mean"),
        trades=("trades", "sum"),
        mean_trade_bp=("mean_trade_bp", "mean"),
    )
    portfolio["return_pct"] = np.expm1(portfolio["log_pnl"]) * 100
    portfolio.to_csv(REPORT / "portfolio.csv", index=False)

    main = portfolio[(portfolio["cost"] == COST) & (portfolio["min_trades"] == MIN_TRADES)]
    table = main.pivot(index="model", columns="period", values="return_pct")
    table["4y_compound_%"] = (
        np.expm1(main.pivot(index="model", columns="period", values="log_pnl").sum(axis=1)) * 100
    )
    table["profitable_years"] = (table[periods] > 0).sum(axis=1)
    table.to_csv(REPORT / "main_portfolio_returns.csv")
    sens = portfolio.groupby(["model", "cost", "min_trades"], as_index=False).agg(
        log_pnl=("log_pnl", "sum"),
        trades=("trades", "sum"),
        profitable_years=("return_pct", lambda s: int((s > 0).sum())),
    )
    sens["4y_compound_%"] = np.expm1(sens["log_pnl"]) * 100
    sens.to_csv(REPORT / "sensitivity.csv", index=False)

    results["daily"] = daily
    main_rows = results[(results["cost"] == COST) & (results["min_trades"] == MIN_TRADES)]
    series: dict[str, pd.Series] = {}
    for (model, asset), group in main_rows.groupby(["model", "asset"]):
        per_period = [
            pd.concat(list(g["daily"]), axis=1).mean(axis=1) for _, g in group.groupby("period")
        ]
        series[f"{model}:{asset}"] = pd.concat(per_period).sort_index()
    for model in models:
        legs = [s for name, s in series.items() if name.startswith(model + ":")]
        series[f"{model}:portfolio"] = pd.concat(legs, axis=1).mean(axis=1)
    matrix = pd.DataFrame(series).fillna(0.0)
    test = bt.bootstrap_mean_test(matrix.to_numpy(), mean_block=10.0, draws=5000, seed=0)
    p = np.asarray(test["p_value"])
    sig = pd.DataFrame(
        {
            "mean_daily_bp": np.asarray(test["mean"]) * 1e4,
            "annualised_%": np.expm1(np.asarray(test["mean"]) * 365) * 100,
            "p_value": p,
            "p_holm": bt.holm(p),
            "p_bh": bt.benjamini_hochberg(p),
        },
        index=matrix.columns,
    ).sort_values("p_value")
    sig.to_csv(REPORT / "significance.csv")
    (REPORT / "reality_check.json").write_text(
        json.dumps({"strategies": len(matrix.columns), "reality_check_p": test["reality_check_p"]}),
        encoding="utf-8",
    )

    skill_rows = []
    for period in periods:
        for model in models[1:]:
            folder = OUT / period / model
            meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
            preds = pd.read_parquet(folder / "test_predictions.parquet")
            label = data.label[preds["row"].to_numpy()]
            skill_rows.append(
                {
                    "period": period,
                    "model": model,
                    "inner_skill": meta["inner_skill"],
                    "test_skill": float(np.mean([w["test_skill"] for w in meta["windows"]])),
                    "test_auc": float(roc_auc_score(label, preds["p_win"])),
                    "minutes": meta["seconds"] / 60,
                    **{k: v for k, v in meta["params"].items() if k != "train_years"},
                    "train_years": meta["params"]["train_years"],
                }
            )
    skill = pd.DataFrame(skill_rows)
    skill.to_csv(REPORT / "skill.csv", index=False)

    with pd.option_context("display.width", 220, "display.max_columns", 30):
        print("portfolio return %, cost 0.24%, min trades 20\n", table.round(1).to_string())
        print("\nsignificance\n", sig.round(4).to_string())
        print("\nreality check p =", round(float(test["reality_check_p"]), 4))
        if len(skill):
            print(
                "\nskill\n",
                skill[["period", "model", "inner_skill", "test_skill", "test_auc", "minutes"]]
                .round(4)
                .to_string(),
            )


def time_one(model: str) -> None:
    import optuna

    data = load_data()
    start = outer_windows(data, PERIODS["2025-26"])[0][0]
    fold_start, fold_stop = inner_folds(start)[0]
    rows = rows_between(data, fold_start, fold_stop)
    study = optuna.create_study(sampler=optuna.samplers.RandomSampler(seed=3))
    for _ in range(3):
        trial = study.ask()
        params = suggest(trial, model)
        began = time.perf_counter()
        prob, info = fit_predict(model, params, data, fold_start, rows)
        skill = log_loss_skill(prob, data.label[rows], prior_of(data, params, fold_start))
        log(f"{model} fit {time.perf_counter() - began:.0f}s skill={skill:+.4f} {info} {params}")
        study.tell(trial, 0.0)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["run", "analyze", "time", "data"])
    parser.add_argument("--model", choices=FILTERS)
    parser.add_argument("--period", choices=list(PERIODS))
    args = parser.parse_args()
    if args.command == "run":
        run_model(args.model, args.period)
    elif args.command == "time":
        time_one(args.model)
    elif args.command == "data":
        began = time.perf_counter()
        data = load_data()
        ok = data.valid
        log(
            f"loaded in {time.perf_counter() - began:.0f}s: hours={data.n} rows={ok.sum()} "
            f"win_rate={np.nanmean(data.label):.4f} "
            f"mean_gross_bp={np.mean(data.side[ok] * data.ret[ok]) * 1e4:.2f} "
            f"mean_offset_h={data.offset[ok].mean():.1f} tabular={data.tabular.shape[1]}"
        )
    else:
        analyze()


if __name__ == "__main__":
    main()

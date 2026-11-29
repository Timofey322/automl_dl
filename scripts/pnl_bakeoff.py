"""Fair PnL bake-off: nested walk-forward HPO with the same trial budget per model.

The last year is split into quarterly outer windows. Before the first and the third
window every model gets the same number of Optuna trials on the same inner walk-forward
folds, the same label/stop options, the same feature sets and the same trading rule
grid. Before every window the current best configuration is refit on all history
before it and trades the window blind.

Usage:
    python scripts/pnl_bakeoff.py run --model lstm
    python scripts/pnl_bakeoff.py summary
"""

from __future__ import annotations

import argparse
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

SYMBOL = "BTC/USDT"
TIMEFRAME = "1h"
COST = 0.0024
OUTER_WINDOWS = 4
TEST_DAYS = 364
INNER_FOLDS = 3
INNER_DAYS = 91
EMBARGO = 48
TRIALS = int(os.environ.get("BAKEOFF_TRIALS", "25"))
HPO_WINDOWS = (0, 2)
TEST_END = os.environ.get("BAKEOFF_TEST_END", "")
BARRIER_K = (1.0, 1.5, 2.0, 3.0)
HORIZONS = (12, 24, 48)
TRAIN_YEARS = (1, 2, 3, 0)
ENTRY_MULTS = (0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0)
SIDES = ("both", "long", "short")
MIN_INNER_TRADES = 20
NO_RULE_PENALTY = -1.0
FINAL_SEEDS = (0, 1, 2)
RANDOM_DRAWS = 1000
HOURS_PER_YEAR = 24 * 365
OUT = Path(os.environ.get("BAKEOFF_OUT", "artifacts/pnl_bakeoff"))

CLASSICAL = ("logreg", "knn", "hgb")
DEEP = ("lstm", "patchtst", "transformer")
MODELS = CLASSICAL + DEEP

BASE = [
    "log_return",
    "range_pct",
    "body_pct",
    "log_volume",
    "volume_change",
    "volatility",
    "atr_pct",
]
ENGINEERED = BASE + [
    "ret_3",
    "ret_6",
    "ret_12",
    "ret_24",
    "vol_z",
    "hour_sin",
    "hour_cos",
    "dow_sin",
    "dow_cos",
]
EXTENDED = ENGINEERED + [
    "ret_48",
    "ret_168",
    "vol_ratio",
    "atr_ratio",
    "high_dist",
    "low_dist",
    "rsi_14",
    "range_z",
]
FEATURE_SETS = {"base": BASE, "engineered": ENGINEERED, "extended": EXTENDED}


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


# ---------------------------------------------------------------- data


def build_panel() -> pd.DataFrame:
    from automl_dl.data import BinanceOHLCVStore
    from automl_dl.features import add_market_features

    candles = BinanceOHLCVStore(Path("data")).load(SYMBOL, TIMEFRAME)
    candles.index = pd.to_datetime(candles.index, utc=True)
    frame = add_market_features(candles)
    close = frame["close"].astype(float)
    for lag in (3, 6, 12, 24, 48, 168):
        frame[f"ret_{lag}"] = np.log(close / close.shift(lag))
    volume_mean = frame["log_volume"].rolling(24).mean()
    volume_std = frame["log_volume"].rolling(24).std()
    frame["vol_z"] = (frame["log_volume"] - volume_mean) / volume_std
    hour = frame.index.hour.to_numpy()
    dow = frame.index.dayofweek.to_numpy()
    frame["hour_sin"] = np.sin(2 * np.pi * hour / 24)
    frame["hour_cos"] = np.cos(2 * np.pi * hour / 24)
    frame["dow_sin"] = np.sin(2 * np.pi * dow / 7)
    frame["dow_cos"] = np.cos(2 * np.pi * dow / 7)
    frame["vol_ratio"] = frame["volatility"] / frame["log_return"].rolling(168).std()
    frame["atr_ratio"] = frame["atr_pct"] / frame["atr_pct"].rolling(168).mean()
    frame["high_dist"] = (frame["high"].rolling(168).max() - close) / frame["atr"]
    frame["low_dist"] = (close - frame["low"].rolling(168).min()) / frame["atr"]
    delta = close.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    frame["rsi_14"] = 100 - 100 / (1 + gain / loss)
    range_mean = frame["range_pct"].rolling(168).mean()
    range_std = frame["range_pct"].rolling(168).std()
    frame["range_z"] = (frame["range_pct"] - range_mean) / range_std
    frame = frame.replace([np.inf, -np.inf], np.nan).dropna(subset=EXTENDED + ["atr"])
    return frame


def barrier_outcomes(frame: pd.DataFrame, k: float, horizon: int) -> dict[str, np.ndarray]:
    """First-touch outcome of symmetric k*ATR barriers, as executed trades.

    A long exits at the upper barrier (take) or lower barrier (stop); a short is the
    mirror. When the bar opens beyond a barrier the fill is the open. When both
    barriers are inside one bar the order is unknown and the trade is booked at
    its stop. Without a touch the trade closes at the horizon close.
    """
    open_ = frame["open"].to_numpy(float)
    high = frame["high"].to_numpy(float)
    low = frame["low"].to_numpy(float)
    close = frame["close"].to_numpy(float)
    atr = frame["atr"].to_numpy(float)
    n = len(close)
    upper = close + k * atr
    lower = close - k * atr
    valid = np.isfinite(atr) & (atr > 0)
    valid[n - horizon :] = False
    label = np.zeros(n)
    long_px = np.full(n, np.nan)
    short_px = np.full(n, np.nan)
    offset = np.full(n, horizon, dtype=np.int64)
    done = np.zeros(n, dtype=bool)
    for step in range(1, horizon + 1):
        m = n - step
        bar_open = np.full(n, np.nan)
        bar_open[:m] = open_[step:]
        hit_up = np.zeros(n, dtype=bool)
        hit_dn = np.zeros(n, dtype=bool)
        hit_up[:m] = high[step:] >= upper[:m]
        hit_dn[:m] = low[step:] <= lower[:m]
        new = valid & ~done & (hit_up | hit_dn)
        both = new & hit_up & hit_dn
        only_up = new & hit_up & ~hit_dn
        only_dn = new & hit_dn & ~hit_up
        up_fill = np.fmax(upper, bar_open)
        dn_fill = np.fmin(lower, bar_open)
        long_px[only_up] = up_fill[only_up]
        long_px[only_dn | both] = dn_fill[only_dn | both]
        short_px[only_dn] = dn_fill[only_dn]
        short_px[only_up | both] = up_fill[only_up | both]
        label[only_up] = 1
        label[only_dn] = -1
        offset[new] = step
        done |= new
    timeout = valid & ~done
    horizon_close = np.full(n, np.nan)
    horizon_close[: n - horizon] = close[horizon:]
    long_px[timeout] = horizon_close[timeout]
    short_px[timeout] = horizon_close[timeout]
    label[~valid] = np.nan
    return {
        "label": label,
        "long_ret": np.log(long_px / close),
        "short_ret": np.log(close / short_px),
        "offset": offset,
    }


@dataclass
class Market:
    frame: pd.DataFrame
    features: dict[str, np.ndarray]
    outcomes: dict[tuple[float, int], dict[str, np.ndarray]]
    atr_pct: np.ndarray
    index: pd.DatetimeIndex


def load_market() -> Market:
    frame = build_panel()
    outcomes = {(k, h): barrier_outcomes(frame, k, h) for k in BARRIER_K for h in HORIZONS}
    features = {name: frame[cols].to_numpy(np.float64) for name, cols in FEATURE_SETS.items()}
    return Market(
        frame=frame,
        features=features,
        outcomes=outcomes,
        atr_pct=frame["atr_pct"].to_numpy(np.float64),
        index=pd.DatetimeIndex(frame.index),
    )


def outer_windows(market: Market) -> list[tuple[int, int]]:
    index = market.index
    end = index[-1]
    if TEST_END:
        end = min(end, pd.Timestamp(TEST_END, tz="UTC"))
    start = end - pd.Timedelta(days=TEST_DAYS)
    edges = [start + i * (end - start) / OUTER_WINDOWS for i in range(OUTER_WINDOWS + 1)]
    positions = [int(index.searchsorted(edge)) for edge in edges]
    positions[-1] = int(index.searchsorted(end, side="right"))
    return [(positions[i], positions[i + 1]) for i in range(OUTER_WINDOWS)]


def inner_folds(market: Market, outer_start: int) -> list[tuple[int, int]]:
    hours = INNER_DAYS * 24
    folds = []
    for i in range(INNER_FOLDS, 0, -1):
        start = outer_start - EMBARGO - i * hours
        folds.append((start, start + hours))
    return folds


def train_positions(start: int, years: int, context: int) -> np.ndarray:
    stop = start - EMBARGO
    first = max(context - 1, 0)
    if years:
        first = max(first, stop - years * HOURS_PER_YEAR)
    return np.arange(first, stop)


# ---------------------------------------------------------------- trading


def make_signal(
    prob: np.ndarray, atr_pct: np.ndarray, k: float, mult: float, side: str
) -> np.ndarray:
    expected = (prob[:, 2] - prob[:, 0]) * k * atr_pct
    signal = np.where(expected > mult * COST, 1, np.where(expected < -mult * COST, -1, 0))
    if side == "long":
        signal[signal < 0] = 0
    elif side == "short":
        signal[signal > 0] = 0
    return signal


def simulate(
    signal: np.ndarray, long_ret: np.ndarray, short_ret: np.ndarray, offset: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """One position at a time; a new entry is allowed from the exit bar on."""
    entries, sides, returns = [], [], []
    free_from = 0
    for i in np.flatnonzero(signal):
        if i < free_from:
            continue
        gross = long_ret[i] if signal[i] > 0 else short_ret[i]
        if not np.isfinite(gross):
            continue
        entries.append(i)
        sides.append(int(signal[i]))
        returns.append(gross - COST)
        free_from = i + int(offset[i])
    return np.array(entries, dtype=np.int64), np.array(sides), np.array(returns)


def best_trading_rule(folds: list[dict[str, np.ndarray]], k: float) -> tuple[float, dict[str, Any]]:
    best_value, best_rule = NO_RULE_PENALTY, {"mult": max(ENTRY_MULTS), "side": "both", "trades": 0}
    for mult in ENTRY_MULTS:
        for side in SIDES:
            total, trades = 0.0, 0
            for fold in folds:
                signal = make_signal(fold["prob"], fold["atr_pct"], k, mult, side)
                _, _, rets = simulate(signal, fold["long_ret"], fold["short_ret"], fold["offset"])
                total += float(rets.sum())
                trades += len(rets)
            if trades >= MIN_INNER_TRADES and total > best_value:
                best_value, best_rule = total, {"mult": mult, "side": side, "trades": trades}
    return best_value, best_rule


# ---------------------------------------------------------------- models


def suggest(trial: Any, model: str) -> dict[str, Any]:
    params: dict[str, Any] = {
        "features": trial.suggest_categorical("features", list(FEATURE_SETS)),
        "k": trial.suggest_categorical("k", list(BARRIER_K)),
        "horizon": trial.suggest_categorical("horizon", list(HORIZONS)),
        "train_years": trial.suggest_categorical("train_years", list(TRAIN_YEARS)),
    }
    if model != "knn":
        params["balanced"] = trial.suggest_categorical("balanced", [True, False])
    if model == "logreg":
        params["C"] = trial.suggest_float("C", 1e-4, 10.0, log=True)
    elif model == "knn":
        params["n_neighbors"] = trial.suggest_int("n_neighbors", 5, 500, log=True)
        params["weights"] = trial.suggest_categorical("weights", ["uniform", "distance"])
        params["metric"] = trial.suggest_categorical("metric", ["euclidean", "manhattan"])
    elif model == "hgb":
        params["learning_rate"] = trial.suggest_float("learning_rate", 0.01, 0.3, log=True)
        params["max_iter"] = trial.suggest_int("max_iter", 50, 600, log=True)
        params["max_leaf_nodes"] = trial.suggest_int("max_leaf_nodes", 4, 128, log=True)
        params["min_samples_leaf"] = trial.suggest_int("min_samples_leaf", 20, 1000, log=True)
        params["l2"] = trial.suggest_float("l2", 1e-3, 10.0, log=True)
        params["max_features"] = trial.suggest_float("max_features", 0.3, 1.0)
    else:
        params["context"] = trial.suggest_categorical("context", [24, 48, 96])
        params["lr"] = trial.suggest_float("lr", 1e-4, 3e-3, log=True)
        params["weight_decay"] = trial.suggest_float("weight_decay", 1e-5, 1e-1, log=True)
        params["dropout"] = trial.suggest_float("dropout", 0.0, 0.4)
        params["steps"] = trial.suggest_int("steps", 100, 800, log=True)
        params["batch"] = trial.suggest_categorical("batch", [256, 512])
        if model == "lstm":
            params["hidden"] = trial.suggest_categorical("hidden", [32, 64, 128])
            params["layers"] = trial.suggest_int("layers", 1, 3)
        elif model == "patchtst":
            params["patch"] = trial.suggest_categorical("patch", [4, 8, 12])
            params["d_model"] = trial.suggest_categorical("d_model", [32, 64, 128])
            params["heads"] = trial.suggest_categorical("heads", [2, 4])
            params["layers"] = trial.suggest_int("layers", 1, 3)
        else:
            params["d_model"] = trial.suggest_categorical("d_model", [32, 64])
            params["heads"] = trial.suggest_categorical("heads", [2, 4])
            params["layers"] = trial.suggest_int("layers", 1, 3)
    return params


def class_weights(y: np.ndarray) -> np.ndarray:
    counts = np.bincount(y, minlength=3).astype(np.float64)
    weights = counts.sum() / np.maximum(counts, 1.0)
    return weights / weights.mean()


def full_proba(model: Any, x: np.ndarray) -> np.ndarray:
    prob = np.zeros((len(x), 3))
    raw = model.predict_proba(x)
    for column, cls in enumerate(model.classes_):
        prob[:, int(cls) + 1] = raw[:, column]
    return prob


def fit_predict(
    model: str,
    params: dict[str, Any],
    market: Market,
    train_pos: np.ndarray,
    pred_pos: np.ndarray,
    seed: int = 0,
) -> np.ndarray:
    from sklearn.preprocessing import StandardScaler

    outcome = market.outcomes[(params["k"], params["horizon"])]
    label = outcome["label"]
    train_pos = train_pos[np.isfinite(label[train_pos])]
    y = label[train_pos].astype(np.int64) + 1
    raw = market.features[params["features"]]
    scaler = StandardScaler().fit(raw[train_pos])
    if model in DEEP:
        values = np.clip(scaler.transform(raw), -6, 6).astype(np.float32)
        return _deep_fit_predict(model, params, values, train_pos, y, pred_pos, seed)
    x_train = scaler.transform(raw[train_pos])
    x_pred = scaler.transform(raw[pred_pos])
    balanced = params.get("balanced", False)
    if model == "logreg":
        from sklearn.linear_model import LogisticRegression

        clf = LogisticRegression(
            C=params["C"], class_weight="balanced" if balanced else None, max_iter=1000
        ).fit(x_train, y - 1)
    elif model == "knn":
        from sklearn.neighbors import KNeighborsClassifier

        clf = KNeighborsClassifier(
            n_neighbors=params["n_neighbors"],
            weights=params["weights"],
            metric=params["metric"],
            n_jobs=int(os.environ.get("BAKEOFF_THREADS", "2")),
        ).fit(x_train, y - 1)
    else:
        from sklearn.ensemble import HistGradientBoostingClassifier

        clf = HistGradientBoostingClassifier(
            learning_rate=params["learning_rate"],
            max_iter=params["max_iter"],
            max_leaf_nodes=params["max_leaf_nodes"],
            min_samples_leaf=params["min_samples_leaf"],
            l2_regularization=params["l2"],
            max_features=params["max_features"],
            class_weight="balanced" if balanced else None,
            early_stopping=False,
            random_state=seed,
        ).fit(x_train, y - 1)
    return full_proba(clf, x_pred)


def _deep_fit_predict(
    model: str,
    params: dict[str, Any],
    values: np.ndarray,
    train_pos: np.ndarray,
    y: np.ndarray,
    pred_pos: np.ndarray,
    seed: int,
) -> np.ndarray:
    import torch
    from torch import nn

    from automl_dl.models import DecisionPatchModel, SequenceLSTMModel, TemporalTransformerModel

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    context = params["context"]
    keep = train_pos >= context - 1
    train_pos, y = train_pos[keep], y[keep]
    n_features = values.shape[1]
    if model == "lstm":
        net: nn.Module = SequenceLSTMModel(
            input_features=n_features,
            hidden_size=params["hidden"],
            n_layers=params["layers"],
            dropout=params["dropout"],
        )
    elif model == "patchtst":
        net = DecisionPatchModel(
            context_length=context,
            patch_length=params["patch"],
            input_features=n_features,
            d_model=params["d_model"],
            n_heads=params["heads"],
            n_layers=params["layers"],
            dropout=params["dropout"],
        )
    else:
        net = TemporalTransformerModel(
            context_length=context,
            input_features=n_features,
            d_model=params["d_model"],
            n_heads=params["heads"],
            n_layers=params["layers"],
            dropout=params["dropout"],
        )
    series = torch.from_numpy(values)
    steps = torch.arange(-context + 1, 1)

    def batch_of(positions: np.ndarray) -> torch.Tensor:
        return series[torch.from_numpy(positions)[:, None] + steps]

    weight = torch.tensor(class_weights(y), dtype=torch.float32) if params["balanced"] else None
    loss_fn = nn.CrossEntropyLoss(weight=weight)
    opt = torch.optim.AdamW(net.parameters(), lr=params["lr"], weight_decay=params["weight_decay"])
    targets = torch.from_numpy(y)
    batch = params["batch"]
    total_steps = params["steps"]
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=params["lr"], total_steps=total_steps)
    net.train()
    done = 0
    while done < total_steps:
        order = rng.permutation(len(train_pos))
        for start in range(0, len(order), batch):
            if done >= total_steps:
                break
            chosen = order[start : start + batch]
            logits = net(batch_of(train_pos[chosen]))["direction_logits"]
            loss = loss_fn(logits, targets[torch.from_numpy(chosen)])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            sched.step()
            done += 1
    net.eval()
    out = []
    with torch.no_grad():
        for start in range(0, len(pred_pos), 2048):
            logits = net(batch_of(pred_pos[start : start + 2048]))["direction_logits"]
            out.append(torch.softmax(logits, dim=-1).numpy())
    return np.vstack(out).astype(np.float64)


# ---------------------------------------------------------------- search


def fold_record(
    market: Market, params: dict[str, Any], positions: np.ndarray, prob: np.ndarray
) -> dict[str, np.ndarray]:
    outcome = market.outcomes[(params["k"], params["horizon"])]
    return {
        "prob": prob,
        "atr_pct": market.atr_pct[positions],
        "long_ret": outcome["long_ret"][positions],
        "short_ret": outcome["short_ret"][positions],
        "offset": outcome["offset"][positions],
        "label": outcome["label"][positions],
    }


def optimise_window(
    model: str, market: Market, outer_start: int, warm: dict[str, Any] | None, window: int
) -> tuple[dict[str, Any], dict[str, Any], pd.DataFrame]:
    import multiprocessing

    import optuna

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    jobs = int(os.environ.get("BAKEOFF_JOBS", "1"))
    name = f"{model}_w{window}"
    if jobs > 1:
        journal = OUT / model / f"study_w{window}.journal"
        journal.unlink(missing_ok=True)
        storage = _journal_storage(journal)
        study = optuna.create_study(direction="maximize", study_name=name, storage=storage)
        if warm:
            study.enqueue_trial(warm)
        context = multiprocessing.get_context("spawn")
        workers = [
            context.Process(target=_worker, args=(model, outer_start, window, str(journal)))
            for _ in range(jobs)
        ]
        for worker in workers:
            worker.start()
        for worker in workers:
            worker.join()
        study = optuna.load_study(study_name=name, storage=_journal_storage(journal))
    else:
        study = optuna.create_study(direction="maximize", study_name=name, sampler=_sampler(window))
        if warm:
            study.enqueue_trial(warm)
        study.optimize(_objective(model, market, outer_start, window), n_trials=TRIALS)
    done = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    rows = [
        {
            "trial": t.number,
            "value": t.value,
            "seconds": t.user_attrs["seconds"],
            **params_from(model, t.params),
            **t.user_attrs["rule"],
        }
        for t in done
    ]
    best = study.best_trial
    return dict(best.params), dict(best.user_attrs["rule"]), pd.DataFrame(rows)


def _sampler(window: int, parallel: bool = False) -> Any:
    import optuna

    seed = window + 100 * int(os.environ.get("BAKEOFF_SAMPLER_SEED", "0"))
    return optuna.samplers.TPESampler(
        seed=None if parallel else seed, n_startup_trials=8, constant_liar=parallel
    )


def _journal_storage(path: Path) -> Any:
    from optuna.storages import JournalStorage
    from optuna.storages.journal import JournalFileBackend, JournalFileOpenLock

    return JournalStorage(JournalFileBackend(str(path), lock_obj=JournalFileOpenLock(str(path))))


def _objective(model: str, market: Market, outer_start: int, window: int) -> Any:
    folds = inner_folds(market, outer_start)

    def objective(trial: Any) -> float:
        import optuna

        if trial.number >= TRIALS:
            trial.study.stop()
            raise optuna.TrialPruned()
        started = time.perf_counter()
        params = suggest(trial, model)
        context = params.get("context", 1)
        records = []
        for start, stop in folds:
            train_pos = train_positions(start, params["train_years"], context)
            pred_pos = np.arange(start, stop)
            prob = fit_predict(model, params, market, train_pos, pred_pos)
            records.append(fold_record(market, params, pred_pos, prob))
        value, rule = best_trading_rule(records, params["k"])
        elapsed = time.perf_counter() - started
        trial.set_user_attr("rule", rule)
        trial.set_user_attr("seconds", elapsed)
        log(
            f"{model} w{window} t{trial.number:02d} pnl={value:+.4f} "
            f"trades={rule.get('trades', 0)} {elapsed:.0f}s {params}"
        )
        return value

    return objective


def _worker(model: str, outer_start: int, window: int, journal: str) -> None:
    import optuna
    import torch
    from optuna.study import MaxTrialsCallback

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    torch.set_num_threads(int(os.environ.get("BAKEOFF_THREADS", "2")))
    market = load_market()
    study = optuna.load_study(
        study_name=f"{model}_w{window}",
        storage=_journal_storage(Path(journal)),
        sampler=_sampler(window, parallel=True),
    )
    study.optimize(
        _objective(model, market, outer_start, window),
        callbacks=[MaxTrialsCallback(TRIALS, states=None)],
    )


def params_from(model: str, raw: dict[str, Any]) -> dict[str, Any]:
    import optuna

    trial = optuna.trial.FixedTrial(raw)
    return suggest(trial, model)


def run_model(model: str) -> None:
    out = OUT / model
    out.mkdir(parents=True, exist_ok=True)
    market = load_market()
    windows = outer_windows(market)
    log(
        f"{model}: rows={len(market.index):,} test={market.index[windows[0][0]]} .. "
        f"{market.index[-1]} windows={len(windows)}"
    )
    seeds = FINAL_SEEDS if model in DEEP else (0,)
    warm: dict[str, Any] | None = None
    started = time.perf_counter()
    window_rows = []
    pred_frames = []
    params: dict[str, Any] = {}
    rule: dict[str, Any] = {}
    for w, (start, stop) in enumerate(windows):
        if w in HPO_WINDOWS:
            raw_best, rule, trials = optimise_window(model, market, start, warm, w)
            trials.to_csv(out / f"trials_w{w}.csv", index=False)
            warm = raw_best
            params = params_from(model, raw_best)
        pred_pos = np.arange(start, stop)
        train_pos = train_positions(start, params["train_years"], params.get("context", 1))
        for seed in seeds:
            prob = fit_predict(model, params, market, train_pos, pred_pos, seed=seed)
            record = fold_record(market, params, pred_pos, prob)
            signal = make_signal(prob, record["atr_pct"], params["k"], rule["mult"], rule["side"])
            frame = pd.DataFrame(
                {
                    "time": market.index[pred_pos],
                    "window": w,
                    "seed": seed,
                    "p_short": prob[:, 0],
                    "p_flat": prob[:, 1],
                    "p_long": prob[:, 2],
                    "signal": signal,
                    "label": record["label"],
                    "long_ret": record["long_ret"],
                    "short_ret": record["short_ret"],
                    "offset": record["offset"],
                }
            )
            pred_frames.append(frame)
        window_rows.append(
            {"window": w, "start": str(market.index[start]), "params": params, "rule": rule}
        )
        log(f"{model} w{w} best inner pnl rule={rule} params={params}")
    predictions = pd.concat(pred_frames, ignore_index=True)
    predictions.to_parquet(out / "test_predictions.parquet")
    meta = {
        "model": model,
        "trials_per_hpo": TRIALS,
        "hpo_windows": list(HPO_WINDOWS),
        "windows": window_rows,
        "seconds": time.perf_counter() - started,
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")
    log(f"{model} done in {meta['seconds'] / 60:.1f} min")


# ---------------------------------------------------------------- summary


def evaluate_predictions(frame: pd.DataFrame, rng: np.random.Generator) -> dict[str, Any]:
    from sklearn.metrics import balanced_accuracy_score

    frame = frame.sort_values("time").reset_index(drop=True)
    signal = frame["signal"].to_numpy()
    long_ret = frame["long_ret"].to_numpy()
    short_ret = frame["short_ret"].to_numpy()
    offset = frame["offset"].to_numpy()
    entries, sides, rets = simulate(signal, long_ret, short_ret, offset)
    total = float(rets.sum())
    equity = np.zeros(len(frame))
    if len(entries):
        np.add.at(equity, entries, rets)
    curve = np.cumsum(equity)
    drawdown = float((curve - np.maximum.accumulate(np.r_[0.0, curve])[1:]).min())
    daily = pd.Series(equity, index=frame["time"]).resample("1D").sum()
    sharpe = float(daily.mean() / daily.std() * np.sqrt(365)) if daily.std() > 0 else 0.0
    labelled = frame["label"].notna()
    pred_class = frame[["p_short", "p_flat", "p_long"]].to_numpy().argmax(axis=1) - 1
    ba = float(
        balanced_accuracy_score(frame.loc[labelled, "label"].astype(int), pred_class[labelled])
    )
    beat = 1.0
    draws = [np.nan]
    if len(entries):
        long_share = float((sides > 0).mean())
        candidates = np.flatnonzero(np.isfinite(long_ret) & np.isfinite(short_ret))
        draws = []
        for _ in range(RANDOM_DRAWS):
            spots = rng.choice(candidates, size=len(entries), replace=False)
            is_long = rng.random(len(spots)) < long_share
            fake = np.where(is_long, long_ret[spots], short_ret[spots]) - COST
            draws.append(fake.mean())
        beat = float(np.mean(np.array(draws) >= rets.mean()))
    windows = frame["window"].to_numpy()
    by_window = {int(w): float(rets[windows[entries] == w].sum()) for w in np.unique(windows)}
    return {
        "log_pnl": total,
        "return_pct": float(np.expm1(total) * 100),
        "trades": int(len(rets)),
        "long_share": float((sides > 0).mean()) if len(sides) else 0.0,
        "win_rate": float((rets > 0).mean()) if len(rets) else 0.0,
        "avg_trade_bp": float(rets.mean() * 1e4) if len(rets) else 0.0,
        "max_drawdown_pct": float(np.expm1(drawdown) * 100),
        "sharpe": sharpe,
        "balanced_accuracy": ba,
        "random_p_value": beat,
        "random_avg_trade_bp": float(np.mean(draws) * 1e4),
        **{f"pnl_q{w + 1}": value for w, value in by_window.items()},
        "equity": pd.Series(curve, index=frame["time"]),
    }


def summary() -> None:
    rng = np.random.default_rng(0)
    market = load_market()
    windows = outer_windows(market)
    test_start, test_end = windows[0][0], windows[-1][1] - 1
    close = market.frame["close"].to_numpy(float)
    rows, curves = [], {}
    for model in MODELS:
        path = OUT / model / "test_predictions.parquet"
        if not path.exists():
            log(f"skip {model}: no predictions")
            continue
        predictions = pd.read_parquet(path)
        meta = json.loads((OUT / model / "meta.json").read_text(encoding="utf-8"))
        per_seed = []
        for seed, group in predictions.groupby("seed"):
            metrics = evaluate_predictions(group, rng)
            curves[f"{model}_s{seed}"] = metrics.pop("equity")
            per_seed.append({"model": model, "seed": int(seed), **metrics})
        seed_frame = pd.DataFrame(per_seed)
        seed_frame.to_csv(OUT / model / "test_by_seed.csv", index=False)
        row = seed_frame.drop(columns=["seed"]).mean(numeric_only=True).to_dict()
        row["return_pct_std"] = (
            float(seed_frame["return_pct"].std(ddof=1)) if len(per_seed) > 1 else 0.0
        )
        for w in HPO_WINDOWS:
            trials = pd.read_csv(OUT / model / f"trials_w{w}.csv")
            row[f"inner_best_w{w}"] = float(trials["value"].max())
        row["seeds"] = len(per_seed)
        row["minutes"] = meta["seconds"] / 60
        row["model"] = model
        rows.append(row)
    buy_hold = float(np.log(close[test_end] / close[test_start]))
    curves["buy_and_hold"] = pd.Series(
        np.log(close[test_start : test_end + 1] / close[test_start]),
        index=market.index[test_start : test_end + 1],
    )
    table = pd.DataFrame(rows).set_index("model").sort_values("log_pnl", ascending=False)
    table.loc["buy_and_hold", ["log_pnl", "return_pct"]] = [buy_hold, np.expm1(buy_hold) * 100]
    table.loc["no_trade", ["log_pnl", "return_pct", "trades"]] = [0.0, 0.0, 0]
    table.to_csv(OUT / "comparison.csv")
    pd.DataFrame(curves).to_csv(OUT / "equity_curves.csv")
    with pd.option_context("display.width", 200, "display.max_columns", 30):
        print(table.round(3).to_string())


def export(target: Path = Path("reports/pnl_bakeoff")) -> None:
    """Copy the small result files into the tracked reports folder."""
    target.mkdir(parents=True, exist_ok=True)
    table = pd.read_csv(OUT / "comparison.csv", index_col=0)
    table.to_csv(target / "comparison.csv")
    curves = pd.read_csv(OUT / "equity_curves.csv", index_col=0, parse_dates=True)
    curves.resample("1D").last().ffill().to_csv(target / "equity_daily.csv")
    chosen, trials = {}, []
    for model in MODELS:
        meta = json.loads((OUT / model / "meta.json").read_text(encoding="utf-8"))
        chosen[model] = {"minutes": meta["seconds"] / 60, "windows": meta["windows"]}
        for w in HPO_WINDOWS:
            frame = pd.read_csv(OUT / model / f"trials_w{w}.csv")
            frame.insert(0, "hpo_window", w)
            frame.insert(0, "model", model)
            trials.append(frame)
        seeds = pd.read_csv(OUT / model / "test_by_seed.csv")
        seeds.to_csv(target / f"{model}_test_by_seed.csv", index=False)
    (target / "chosen_params.json").write_text(
        json.dumps(chosen, indent=2, default=str), encoding="utf-8"
    )
    pd.concat(trials, ignore_index=True).to_csv(target / "trials.csv", index=False)
    rows = []
    for seed, folder in ((0, OUT), *((s, Path(f"{OUT}_seed{s}")) for s in (1, 2))):
        path = folder / "comparison.csv"
        if not path.exists():
            continue
        frame = pd.read_csv(path, index_col=0)
        for model in CLASSICAL:
            if model in frame.index:
                rows.append(
                    {
                        "sampler_seed": seed,
                        "model": model,
                        "return_pct": frame.loc[model, "return_pct"],
                        "trades": frame.loc[model, "trades"],
                        "random_p_value": frame.loc[model, "random_p_value"],
                    }
                )
    pd.DataFrame(rows).to_csv(target / "hpo_seed_check.csv", index=False)
    log(f"exported to {target}")


PERIOD_DIRS = {
    "2022-23": Path("artifacts/pnl_bakeoff_periods/2023"),
    "2023-24": Path("artifacts/pnl_bakeoff_periods/2024"),
    "2024-25": Path("artifacts/pnl_bakeoff_periods/2025"),
    "2025-26": Path("artifacts/pnl_bakeoff"),
}


def periods_summary(target: Path = Path("reports/pnl_bakeoff")) -> None:
    """Return, trades and significance of every model on every test year."""
    frames = {}
    for label, folder in PERIOD_DIRS.items():
        path = folder / "comparison.csv"
        if path.exists():
            frames[label] = pd.read_csv(path, index_col=0)
    if not frames:
        log("no period results yet")
        return
    order = [*MODELS, "buy_and_hold"]
    returns = pd.DataFrame({k: v["return_pct"] for k, v in frames.items()}).reindex(order)
    trades = pd.DataFrame({k: v["trades"] for k, v in frames.items()}).reindex(MODELS)
    p_values = pd.DataFrame({k: v["random_p_value"] for k, v in frames.items()}).reindex(MODELS)
    log_pnl = pd.DataFrame({k: v["log_pnl"] for k, v in frames.items()}).reindex(order)
    returns["compound_%"] = np.expm1(log_pnl.sum(axis=1, min_count=1)) * 100
    returns["mean_%"] = returns[list(frames)].mean(axis=1)
    returns["profitable"] = (returns[list(frames)] > 0).sum(axis=1).astype(str) + f"/{len(frames)}"
    beats = returns[list(frames)].sub(returns.loc["buy_and_hold", list(frames)], axis=1) > 0
    returns["beats_hold"] = beats.sum(axis=1).astype(str) + f"/{len(frames)}"
    target.mkdir(parents=True, exist_ok=True)
    returns.to_csv(target / "periods_returns.csv")
    trades.to_csv(target / "periods_trades.csv")
    p_values.to_csv(target / "periods_p_values.csv")
    with pd.option_context("display.width", 200):
        print("return, %\n", returns.round(1).to_string())
        print("\ntrades\n", trades.round(0).to_string())
        print("\np-value vs random entries\n", p_values.round(3).to_string())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["run", "summary", "time", "export", "periods"])
    parser.add_argument("--model", choices=MODELS)
    args = parser.parse_args()
    threads = int(os.environ.get("BAKEOFF_THREADS", "2"))
    import torch

    torch.set_num_threads(threads)
    if args.command == "run":
        run_model(args.model)
    elif args.command == "time":
        time_one(args.model)
    elif args.command == "export":
        export()
    elif args.command == "periods":
        periods_summary()
    else:
        summary()


def time_one(model: str) -> None:
    """Rough cost of one trial with the heaviest plausible settings."""
    import optuna

    market = load_market()
    windows = outer_windows(market)
    start = inner_folds(market, windows[0][0])[0][0]
    sampler = optuna.samplers.RandomSampler(seed=1)
    study = optuna.create_study(sampler=sampler)
    for _ in range(3):
        trial = study.ask()
        params = suggest(trial, model)
        train_pos = train_positions(start, params["train_years"], params.get("context", 1))
        began = time.perf_counter()
        fit_predict(model, params, market, train_pos, np.arange(start, start + INNER_DAYS * 24))
        log(f"{model} one fit {time.perf_counter() - began:.1f}s n_train={len(train_pos)} {params}")
        study.tell(trial, 0.0)


if __name__ == "__main__":
    main()

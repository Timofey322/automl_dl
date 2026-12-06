"""PnL bake-off v2: pooled assets, log-loss tuning, separate entry-rule calibration.

Differences from pnl_bakeoff.py:

* one model is trained on BTC, ETH, BNB and SOL together (asset one-hot is a feature);
* hyperparameters are tuned by log-loss skill against the class prior, not by PnL;
* the entry rule (threshold in bp of expected move, allowed side) is calibrated per
  asset on the inner out-of-fold predictions afterwards, so predictions do not depend
  on the commission and the cost/minimum-trades sensitivity is exact;
* iterative models (HGB, networks) train until early stopping on a purged
  chronological validation tail, without a step cap below MAX_STEPS;
* a feature set with taker flow, funding and cross-asset context is available.

With ``BAKEOFF_DATA=close`` only the hourly close price of each asset is used: no
open, high, low, volume, flow or funding. Volatility is the EWMA standard deviation
of hourly returns, barriers are touched by the price path itself and every feature
is a function of the four close series.

Usage:
    python scripts/bakeoff_v2.py run --model lstm --period 2025-26
    python scripts/bakeoff_v2.py analyze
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

from automl_dl import backtest as bt

ASSETS = ("BTC", "ETH", "BNB", "SOL")
PERIODS = {
    "2022-23": "2023-11-15 07:00",
    "2023-24": "2024-11-15 07:00",
    "2024-25": "2025-11-15 07:00",
    "2025-26": "2026-11-15 07:00",
}
COST = 0.0024
COSTS = (0.0, 0.0005, 0.001, 0.0024)
MIN_TRADES = 20
MIN_TRADES_GRID = (5, 20, 50, 100)
THRESHOLDS_BP = (0, 5, 10, 15, 20, 30, 40, 60, 90, 130)
SIDES = ("both", "long", "short")
OUTER_WINDOWS = 4
TEST_DAYS = 364
INNER_FOLDS = 3
INNER_DAYS = 91
EMBARGO = 48
TRIALS = int(os.environ.get("BAKEOFF_TRIALS", "25"))
DATA = os.environ.get("BAKEOFF_DATA", "ohlc")
if DATA not in ("ohlc", "close"):
    raise ValueError(f"BAKEOFF_DATA must be ohlc or close, got {DATA!r}")
# Close-only barriers are in units of hourly return std, which is smaller than the ATR.
BARRIER_K = (1.0, 1.5, 2.0, 3.0) if DATA == "ohlc" else (1.0, 2.0, 3.0, 4.0, 6.0)
HORIZONS = (12, 24, 48)
TRAIN_YEARS = (1, 2, 3, 0)
VAL_FRACTION = 0.1
MAX_STEPS = 20_000
EVAL_EVERY = 100
PATIENCE = 5
VAL_SAMPLE = 8192
WARMUP = 100
SEEDS = (0, 1, 2)
HOURS_PER_YEAR = 24 * 365
SUFFIX = "v2" if DATA == "ohlc" else "close"
OUT = Path(os.environ.get("BAKEOFF_OUT", f"artifacts/bakeoff_{SUFFIX}"))
REPORT = Path(f"reports/bakeoff_{SUFFIX}")

CLASSICAL = ("logreg", "knn", "hgb")
DEEP = ("lstm", "patchtst", "transformer")
MODELS = CLASSICAL + DEEP
STOCHASTIC = ("hgb", *DEEP)

ONEHOT = [f"is_{asset.lower()}" for asset in ASSETS]
ENGINEERED = [
    "log_return",
    "range_pct",
    "body_pct",
    "log_volume",
    "volume_change",
    "volatility",
    "atr_pct",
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
FLOW = [
    "flow_imb",
    "flow_imb_6",
    "flow_imb_24",
    "flow_z",
    "trades_z",
    "size_z",
    "funding_rate",
    "funding_3d",
    "mkt_ret_1",
    "mkt_ret_24",
    "rel_ret_24",
    "btc_ret_24",
]
CLOSE_BASIC = [
    "log_return",
    "ret_3",
    "ret_6",
    "ret_12",
    "ret_24",
    "vol_pct",
    "hour_sin",
    "hour_cos",
    "dow_sin",
    "dow_cos",
]
CLOSE_EXTENDED = CLOSE_BASIC + [
    "ret_48",
    "ret_168",
    "vol_ratio",
    "vol_change",
    "abs_ret_z",
    "max_dist",
    "min_dist",
    "ma_dist_24",
    "ma_dist_168",
    "rsi_14",
]
CLOSE_CROSS = ["mkt_ret_1", "mkt_ret_24", "rel_ret_24", "btc_ret_24", "mkt_vol_ratio"]
if DATA == "ohlc":
    FEATURE_SETS = {
        "engineered": ENGINEERED + ONEHOT,
        "extended": EXTENDED + ONEHOT,
        "full": EXTENDED + FLOW + ONEHOT,
    }
else:
    FEATURE_SETS = {
        "basic": CLOSE_BASIC + ONEHOT,
        "extended": CLOSE_EXTENDED + ONEHOT,
        "cross": CLOSE_EXTENDED + CLOSE_CROSS + ONEHOT,
    }


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


# ---------------------------------------------------------------- data


def _zscore(series: pd.Series, window: int) -> pd.Series:
    return (series - series.rolling(window).mean()) / series.rolling(window).std()


def build_asset(asset: str) -> pd.DataFrame:
    from automl_dl.data import BinanceOHLCVStore
    from automl_dl.features import add_market_features

    candles = BinanceOHLCVStore(Path("data")).load(f"{asset}/USDT", "1h")
    candles.index = pd.to_datetime(candles.index, utc=True)
    frame = add_market_features(candles)
    close = frame["close"].astype(float)
    for lag in (3, 6, 12, 24, 48, 168):
        frame[f"ret_{lag}"] = np.log(close / close.shift(lag))
    frame["vol_z"] = _zscore(frame["log_volume"], 24)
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
    frame["range_z"] = _zscore(frame["range_pct"], 168)

    folder = Path("data/raw") / f"{asset}-USDT"
    flow = pd.read_parquet(folder / "flow_1h.parquet").reindex(frame.index)
    volume = flow["volume"].where(flow["volume"] > 0)
    signed = 2 * flow["taker_buy_base"] - flow["volume"]
    frame["flow_imb"] = signed / volume
    frame["flow_imb_6"] = signed.rolling(6).sum() / volume.rolling(6).sum()
    frame["flow_imb_24"] = signed.rolling(24).sum() / volume.rolling(24).sum()
    frame["flow_z"] = _zscore(frame["flow_imb"], 168)
    frame["trades_z"] = _zscore(np.log1p(flow["trades"]), 168)
    frame["size_z"] = _zscore(np.log(volume / flow["trades"].where(flow["trades"] > 0)), 168)

    # A bar opened at t closes at t+1h; funding settled at or before the close is known.
    funding = pd.read_parquet(folder / "funding.parquet").sort_index()
    funding.index = funding.index.as_unit("ns")
    funding["funding_3d"] = funding["funding_rate"].rolling(9, min_periods=1).mean()
    closes = pd.DataFrame({"close_time": (frame.index + pd.Timedelta(hours=1)).as_unit("ns")})
    merged = pd.merge_asof(
        closes,
        funding.reset_index(names="funding_time"),
        left_on="close_time",
        right_on="funding_time",
        direction="backward",
    )
    frame["funding_rate"] = merged["funding_rate"].to_numpy()
    frame["funding_3d"] = merged["funding_3d"].to_numpy()
    for other in ASSETS:
        frame[f"is_{other.lower()}"] = float(other == asset)
    return frame


def build_asset_close(asset: str) -> pd.DataFrame:
    from automl_dl.data import BinanceOHLCVStore

    candles = BinanceOHLCVStore(Path("data")).load(f"{asset}/USDT", "1h")
    close = candles["close"].astype(float)
    close.index = pd.to_datetime(close.index, utc=True)
    frame = pd.DataFrame({"close": close})
    log_return = np.log(close / close.shift(1))
    frame["log_return"] = log_return
    for lag in (3, 6, 12, 24, 48, 168):
        frame[f"ret_{lag}"] = np.log(close / close.shift(lag))
    vol = log_return.ewm(span=24, min_periods=24).std()
    frame["vol_pct"] = vol
    frame["atr"] = close * vol
    frame["atr_pct"] = vol
    frame["vol_ratio"] = vol / log_return.rolling(168).std()
    frame["vol_change"] = np.log(vol / vol.shift(24))
    frame["abs_ret_z"] = _zscore(log_return.abs(), 168)
    frame["max_dist"] = np.log(close.rolling(168).max() / close) / vol
    frame["min_dist"] = np.log(close / close.rolling(168).min()) / vol
    frame["ma_dist_24"] = np.log(close / close.rolling(24).mean()) / vol
    frame["ma_dist_168"] = np.log(close / close.rolling(168).mean()) / vol
    delta = close.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    frame["rsi_14"] = 100 - 100 / (1 + gain / loss)
    hour = frame.index.hour.to_numpy()
    dow = frame.index.dayofweek.to_numpy()
    frame["hour_sin"] = np.sin(2 * np.pi * hour / 24)
    frame["hour_cos"] = np.cos(2 * np.pi * hour / 24)
    frame["dow_sin"] = np.sin(2 * np.pi * dow / 7)
    frame["dow_cos"] = np.cos(2 * np.pi * dow / 7)
    for other in ASSETS:
        frame[f"is_{other.lower()}"] = float(other == asset)
    return frame


@dataclass
class Market:
    index: pd.DatetimeIndex
    n: int
    features: dict[str, np.ndarray]
    outcomes: dict[tuple[float, int], bt.BarrierOutcomes]
    atr_pct: np.ndarray  # barrier unit as a fraction of price: ATR, or return std for close

    close: np.ndarray


def load_market() -> Market:
    build = build_asset if DATA == "ohlc" else build_asset_close
    frames = {asset: build(asset) for asset in ASSETS}
    log_returns = pd.DataFrame({a: f["log_return"] for a, f in frames.items()})
    ret_24 = pd.DataFrame({a: f["ret_24"] for a, f in frames.items()})
    for frame in frames.values():
        frame["mkt_ret_1"] = log_returns.mean(axis=1)
        frame["mkt_ret_24"] = ret_24.mean(axis=1)
        frame["rel_ret_24"] = frame["ret_24"] - frame["mkt_ret_24"]
        frame["btc_ret_24"] = ret_24["BTC"]
        frame["mkt_vol_ratio"] = (
            frame["mkt_ret_1"].ewm(span=24, min_periods=24).std()
            / frame["mkt_ret_1"].rolling(168).std()
        )
    prices = {"atr", "atr_pct", "close"} | ({"open", "high", "low"} if DATA == "ohlc" else set())
    needed = sorted(set().union(*FEATURE_SETS.values()) | prices)
    common = None
    for frame in frames.values():
        clean = frame[needed].replace([np.inf, -np.inf], np.nan).dropna().index
        common = clean if common is None else common.intersection(clean)
    assert common is not None
    frames = {a: f.loc[common] for a, f in frames.items()}
    features = {
        name: np.vstack([frames[a][cols].to_numpy(np.float64) for a in ASSETS])
        for name, cols in FEATURE_SETS.items()
    }
    outcomes = {}
    for k in BARRIER_K:
        for h in HORIZONS:
            if DATA == "ohlc":
                parts = [bt.barrier_outcomes(frames[a], k, h) for a in ASSETS]
            else:
                parts = [
                    bt.close_barrier_outcomes(
                        frames[a]["close"].to_numpy(np.float64),
                        frames[a]["atr"].to_numpy(np.float64),
                        k,
                        h,
                    )
                    for a in ASSETS
                ]
            outcomes[(k, h)] = bt.BarrierOutcomes(
                label=np.concatenate([p.label for p in parts]),
                long_ret=np.concatenate([p.long_ret for p in parts]),
                short_ret=np.concatenate([p.short_ret for p in parts]),
                offset=np.concatenate([p.offset for p in parts]),
            )
    return Market(
        index=pd.DatetimeIndex(common),
        n=len(common),
        features=features,
        outcomes=outcomes,
        atr_pct=np.concatenate([frames[a]["atr_pct"].to_numpy(np.float64) for a in ASSETS]),
        close=np.concatenate([frames[a]["close"].to_numpy(np.float64) for a in ASSETS]),
    )


def outer_windows(market: Market, test_end: str) -> list[tuple[int, int]]:
    index = market.index
    end = min(index[-1], pd.Timestamp(test_end, tz="UTC"))
    start = end - pd.Timedelta(days=TEST_DAYS)
    edges = [start + i * (end - start) / OUTER_WINDOWS for i in range(OUTER_WINDOWS + 1)]
    positions = [int(index.searchsorted(edge)) for edge in edges]
    positions[-1] = int(index.searchsorted(end, side="right"))
    return [(positions[i], positions[i + 1]) for i in range(OUTER_WINDOWS)]


def inner_folds(outer_start: int) -> list[tuple[int, int]]:
    hours = INNER_DAYS * 24
    return [
        (outer_start - EMBARGO - i * hours, outer_start - EMBARGO - (i - 1) * hours)
        for i in range(INNER_FOLDS, 0, -1)
    ]


def local_train_range(start: int, years: int, context: int) -> tuple[int, int]:
    stop = start - EMBARGO
    first = max(context - 1, 0)
    if years:
        first = max(first, stop - years * HOURS_PER_YEAR)
    return first, stop


def pooled(market: Market, first: int, stop: int) -> np.ndarray:
    """Global row positions of local times [first, stop) for every asset."""
    local = np.arange(first, stop)
    return np.concatenate([a * market.n + local for a in range(len(ASSETS))])


def split_positions(
    market: Market, start: int, years: int, context: int, early_stop: bool
) -> tuple[np.ndarray, np.ndarray | None]:
    first, stop = local_train_range(start, years, context)
    if not early_stop:
        return pooled(market, first, stop), None
    val_start = stop - int((stop - first) * VAL_FRACTION)
    return pooled(market, first, val_start - EMBARGO), pooled(market, val_start, stop)


# ---------------------------------------------------------------- models


def suggest(trial: Any, model: str) -> dict[str, Any]:
    params: dict[str, Any] = {
        "features": trial.suggest_categorical("features", list(FEATURE_SETS)),
        "k": trial.suggest_categorical("k", list(BARRIER_K)),
        "horizon": trial.suggest_categorical("horizon", list(HORIZONS)),
        "train_years": trial.suggest_categorical("train_years", list(TRAIN_YEARS)),
    }
    if model == "logreg":
        params["C"] = trial.suggest_float("C", 1e-4, 10.0, log=True)
    elif model == "knn":
        params["n_neighbors"] = trial.suggest_int("n_neighbors", 5, 1000, log=True)
        params["weights"] = trial.suggest_categorical("weights", ["uniform", "distance"])
        params["metric"] = trial.suggest_categorical("metric", ["euclidean", "manhattan"])
    elif model == "hgb":
        params["learning_rate"] = trial.suggest_float("learning_rate", 0.01, 0.3, log=True)
        params["max_leaf_nodes"] = trial.suggest_int("max_leaf_nodes", 4, 256, log=True)
        params["min_samples_leaf"] = trial.suggest_int("min_samples_leaf", 20, 2000, log=True)
        params["l2"] = trial.suggest_float("l2", 1e-3, 10.0, log=True)
        params["max_features"] = trial.suggest_float("max_features", 0.3, 1.0)
    else:
        params["context"] = trial.suggest_categorical("context", [24, 48, 96])
        params["lr"] = trial.suggest_float("lr", 1e-4, 3e-3, log=True)
        params["weight_decay"] = trial.suggest_float("weight_decay", 1e-5, 1e-1, log=True)
        params["dropout"] = trial.suggest_float("dropout", 0.0, 0.5)
        params["batch"] = trial.suggest_categorical("batch", [256, 512])
        if model == "lstm":
            params["hidden"] = trial.suggest_categorical("hidden", [32, 64, 128, 256])
            params["layers"] = trial.suggest_int("layers", 1, 4)
        elif model == "patchtst":
            params["patch"] = trial.suggest_categorical("patch", [4, 8, 12])
            params["d_model"] = trial.suggest_categorical("d_model", [32, 64, 128, 256])
            params["heads"] = trial.suggest_categorical("heads", [2, 4, 8])
            params["layers"] = trial.suggest_int("layers", 1, 4)
        else:
            params["d_model"] = trial.suggest_categorical("d_model", [32, 64, 128])
            params["heads"] = trial.suggest_categorical("heads", [2, 4, 8])
            params["layers"] = trial.suggest_int("layers", 1, 4)
    return params


def params_from(model: str, raw: dict[str, Any]) -> dict[str, Any]:
    import optuna

    return suggest(optuna.trial.FixedTrial(raw), model)


def full_proba(model: Any, x: np.ndarray) -> np.ndarray:
    prob = np.full((len(x), 3), 1e-6)
    raw = model.predict_proba(x)
    for column, cls in enumerate(model.classes_):
        prob[:, int(cls) + 1] = raw[:, column]
    prob = np.clip(prob, 1e-6, 1.0)
    return prob / prob.sum(axis=1, keepdims=True)


def fit_predict(
    model: str,
    params: dict[str, Any],
    market: Market,
    start: int,
    pred_pos: np.ndarray,
    seed: int = 0,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Train on history before local time ``start`` and predict global ``pred_pos``."""
    from sklearn.preprocessing import StandardScaler

    label = market.outcomes[(params["k"], params["horizon"])].label
    context = params.get("context", 1)
    early = model in ("hgb", *DEEP)
    train_pos, val_pos = split_positions(market, start, params["train_years"], context, early)
    train_pos = train_pos[np.isfinite(label[train_pos])]
    if val_pos is not None:
        val_pos = val_pos[np.isfinite(label[val_pos])]
    y = label[train_pos].astype(np.int64) + 1
    raw = market.features[params["features"]]
    scaler = StandardScaler().fit(raw[train_pos])
    info: dict[str, Any] = {"n_train": int(len(train_pos))}
    if model in DEEP:
        assert val_pos is not None
        values = np.clip(scaler.transform(raw), -6, 6).astype(np.float32)
        y_val = label[val_pos].astype(np.int64) + 1
        prob, steps = _deep(model, params, values, train_pos, y, val_pos, y_val, pred_pos, seed)
        info["steps"] = steps
        return prob, info
    x_train = scaler.transform(raw[train_pos])
    x_pred = scaler.transform(raw[pred_pos])
    threads = int(os.environ.get("BAKEOFF_THREADS", "2"))
    if model == "logreg":
        from sklearn.linear_model import LogisticRegression

        clf = LogisticRegression(C=params["C"], max_iter=2000).fit(x_train, y - 1)
    elif model == "knn":
        from sklearn.neighbors import KNeighborsClassifier

        clf = KNeighborsClassifier(
            n_neighbors=params["n_neighbors"],
            weights=params["weights"],
            metric=params["metric"],
            n_jobs=threads,
        ).fit(x_train, y - 1)
    else:
        from sklearn.ensemble import HistGradientBoostingClassifier

        assert val_pos is not None
        clf = HistGradientBoostingClassifier(
            learning_rate=params["learning_rate"],
            max_iter=5000,
            max_leaf_nodes=params["max_leaf_nodes"],
            min_samples_leaf=params["min_samples_leaf"],
            l2_regularization=params["l2"],
            max_features=params["max_features"],
            early_stopping=True,
            n_iter_no_change=50,
            scoring="loss",
            random_state=seed,
        ).fit(
            x_train,
            y - 1,
            X_val=scaler.transform(raw[val_pos]),
            y_val=label[val_pos].astype(np.int64),
        )
        info["iterations"] = int(clf.n_iter_)
    return full_proba(clf, x_pred), info


def _deep(
    model: str,
    params: dict[str, Any],
    values: np.ndarray,
    train_pos: np.ndarray,
    y: np.ndarray,
    val_pos: np.ndarray,
    y_val: np.ndarray,
    pred_pos: np.ndarray,
    seed: int,
) -> tuple[np.ndarray, int]:
    import torch
    from torch import nn

    from automl_dl.models import DecisionPatchModel, SequenceLSTMModel, TemporalTransformerModel

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    context = params["context"]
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
    offsets = torch.arange(-context + 1, 1)

    def windows(positions: np.ndarray) -> torch.Tensor:
        return series[torch.from_numpy(positions)[:, None] + offsets]

    def logits_of(positions: np.ndarray) -> torch.Tensor:
        out = [
            net(windows(positions[i : i + 2048]))["direction_logits"]
            for i in range(0, len(positions), 2048)
        ]
        return torch.cat(out)

    if len(val_pos) > VAL_SAMPLE:
        chosen = np.sort(rng.choice(len(val_pos), VAL_SAMPLE, replace=False))
        val_pos, y_val = val_pos[chosen], y_val[chosen]
    val_target = torch.from_numpy(y_val)
    targets = torch.from_numpy(y)
    loss_fn = nn.CrossEntropyLoss()
    opt = torch.optim.AdamW(net.parameters(), lr=params["lr"], weight_decay=params["weight_decay"])
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / WARMUP))
    batch = params["batch"]
    best_loss, best_state, best_step, waited, step = np.inf, None, 0, 0, 0
    while step < MAX_STEPS and waited < PATIENCE:
        order = rng.permutation(len(train_pos))
        for begin in range(0, len(order), batch):
            net.train()
            idx = order[begin : begin + batch]
            loss = loss_fn(
                net(windows(train_pos[idx]))["direction_logits"],
                targets[torch.from_numpy(idx)],
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            sched.step()
            step += 1
            if step % EVAL_EVERY == 0:
                net.eval()
                with torch.no_grad():
                    val_loss = float(loss_fn(logits_of(val_pos), val_target))
                if val_loss < best_loss - 1e-4:
                    best_loss, best_step, waited = val_loss, step, 0
                    best_state = copy.deepcopy(net.state_dict())
                else:
                    waited += 1
            if step >= MAX_STEPS or waited >= PATIENCE:
                break
    if best_state is not None:
        net.load_state_dict(best_state)
    net.eval()
    with torch.no_grad():
        prob = torch.softmax(logits_of(pred_pos), dim=-1).numpy().astype(np.float64)
    return prob, best_step


def log_loss_skill(prob: np.ndarray, label: np.ndarray, prior: np.ndarray) -> float:
    """1 - LL(model) / LL(class prior); 0 means no better than base rates."""
    y = label.astype(np.int64) + 1
    ll_model = -np.mean(np.log(np.clip(prob[np.arange(len(y)), y], 1e-6, 1.0)))
    ll_prior = -np.mean(np.log(prior[y]))
    return float(1.0 - ll_model / ll_prior)


def class_prior(market: Market, params: dict[str, Any], start: int) -> np.ndarray:
    label = market.outcomes[(params["k"], params["horizon"])].label
    first, stop = local_train_range(start, params["train_years"], params.get("context", 1))
    y = label[pooled(market, first, stop)]
    y = y[np.isfinite(y)].astype(np.int64) + 1
    counts = np.bincount(y, minlength=3).astype(np.float64) + 1.0
    return counts / counts.sum()


# ---------------------------------------------------------------- search


def _journal_storage(path: Path) -> Any:
    from optuna.storages import JournalStorage
    from optuna.storages.journal import JournalFileBackend, JournalFileOpenLock

    return JournalStorage(JournalFileBackend(str(path), lock_obj=JournalFileOpenLock(str(path))))


def _objective(model: str, market: Market, outer_start: int, out: Path) -> Any:
    folds = inner_folds(outer_start)

    def objective(trial: Any) -> float:
        import optuna

        if trial.number >= TRIALS:
            trial.study.stop()
            raise optuna.TrialPruned()
        started = time.perf_counter()
        params = suggest(trial, model)
        label = market.outcomes[(params["k"], params["horizon"])].label
        skills, probs, positions, infos = [], [], [], []
        for start, stop in folds:
            pred_pos = pooled(market, start, stop)
            prob, info = fit_predict(model, params, market, start, pred_pos)
            ok = np.isfinite(label[pred_pos])
            prior = class_prior(market, params, start)
            skills.append(log_loss_skill(prob[ok], label[pred_pos][ok], prior))
            probs.append(prob)
            positions.append(pred_pos)
            infos.append(info)
        value = float(np.mean(skills))
        np.savez_compressed(
            out / f"oof_t{trial.number:02d}.npz",
            prob=np.concatenate(probs),
            pos=np.concatenate(positions),
            fold=np.concatenate([np.full(len(p), i) for i, p in enumerate(positions)]),
        )
        elapsed = time.perf_counter() - started
        trial.set_user_attr("seconds", elapsed)
        trial.set_user_attr("fold_skill", skills)
        trial.set_user_attr("info", infos)
        log(
            f"{model} t{trial.number:02d} skill={value:+.4f} folds={np.round(skills, 4).tolist()} "
            f"{elapsed:.0f}s {infos[-1]} {params}"
        )
        return value

    return objective


def _worker(model: str, period: str, outer_start: int, journal: str) -> None:
    import optuna
    import torch
    from optuna.study import MaxTrialsCallback

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    torch.set_num_threads(int(os.environ.get("BAKEOFF_THREADS", "2")))
    market = load_market()
    study = optuna.load_study(
        study_name=f"{model}_{period}",
        storage=_journal_storage(Path(journal)),
        sampler=optuna.samplers.TPESampler(n_startup_trials=8, constant_liar=True),
    )
    study.optimize(
        _objective(model, market, outer_start, OUT / period / model),
        callbacks=[MaxTrialsCallback(TRIALS, states=None)],
    )


def optimise(model: str, period: str, market: Market, outer_start: int) -> Any:
    import multiprocessing

    import optuna

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    out = OUT / period / model
    jobs = int(os.environ.get("BAKEOFF_JOBS", "1"))
    journal = out / "study.journal"
    journal.unlink(missing_ok=True)
    name = f"{model}_{period}"
    if jobs > 1:
        optuna.create_study(
            direction="maximize", study_name=name, storage=_journal_storage(journal)
        )
        context = multiprocessing.get_context("spawn")
        workers = [
            context.Process(target=_worker, args=(model, period, outer_start, str(journal)))
            for _ in range(jobs)
        ]
        for worker in workers:
            worker.start()
        for worker in workers:
            worker.join()
        return optuna.load_study(study_name=name, storage=_journal_storage(journal))
    study = optuna.create_study(
        direction="maximize",
        study_name=name,
        sampler=optuna.samplers.TPESampler(seed=0, n_startup_trials=8),
    )
    study.optimize(_objective(model, market, outer_start, out), n_trials=TRIALS)
    return study


def run_model(model: str, period: str) -> None:
    import optuna

    out = OUT / period / model
    out.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    market = load_market()
    windows = outer_windows(market, PERIODS[period])
    first, last = market.index[windows[0][0]], market.index[windows[-1][1] - 1]
    log(f"{model} {period}: test {first} .. {last}")
    study = optimise(model, period, market, windows[0][0])
    done = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    pd.DataFrame(
        [
            {
                "trial": t.number,
                "skill": t.value,
                "seconds": t.user_attrs["seconds"],
                **params_from(model, t.params),
            }
            for t in done
        ]
    ).to_csv(out / "trials.csv", index=False)
    best = study.best_trial
    params = params_from(model, best.params)
    (out / f"oof_t{best.number:02d}.npz").replace(out / "oof_best.npz")
    for path in out.glob("oof_t*.npz"):
        path.unlink()
    log(f"{model} {period} best t{best.number} skill={best.value:+.4f} {params}")

    label = market.outcomes[(params["k"], params["horizon"])].label
    seeds = SEEDS if model in STOCHASTIC else (0,)
    frames, window_info = [], []
    for w, (start, stop) in enumerate(windows):
        pred_pos = pooled(market, start, stop)
        prior = class_prior(market, params, start)
        ok = np.isfinite(label[pred_pos])
        for seed in seeds:
            prob, info = fit_predict(model, params, market, start, pred_pos, seed=seed)
            skill = log_loss_skill(prob[ok], label[pred_pos][ok], prior)
            window_info.append({"window": w, "seed": seed, "test_skill": skill, **info})
            log(f"{model} {period} w{w} s{seed} test skill={skill:+.4f} {info}")
            frames.append(
                pd.DataFrame(
                    {
                        "pos": pred_pos,
                        "window": w,
                        "seed": seed,
                        "p_short": prob[:, 0],
                        "p_flat": prob[:, 1],
                        "p_long": prob[:, 2],
                    }
                )
            )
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
    (out / "meta.json").write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")
    log(f"{model} {period} done in {meta['seconds'] / 60:.1f} min")


# ---------------------------------------------------------------- analysis


def asset_slices(market: Market, positions: np.ndarray) -> list[np.ndarray]:
    asset = positions // market.n
    return [np.flatnonzero(asset == a) for a in range(len(ASSETS))]


def calibrate_rule(
    prob: np.ndarray,
    fold: np.ndarray,
    positions: np.ndarray,
    market: Market,
    params: dict[str, Any],
    cost: float,
    min_trades: int,
) -> dict[str, Any]:
    """Best (threshold, side) by inner PnL for one asset; rows are that asset's OOF."""
    outcome = market.outcomes[(params["k"], params["horizon"])]
    best = {"threshold_bp": max(THRESHOLDS_BP), "side": "both", "inner_pnl": -np.inf, "trades": 0}
    for threshold in THRESHOLDS_BP:
        for side in SIDES:
            total, trades = 0.0, 0
            for f in np.unique(fold):
                rows = np.flatnonzero(fold == f)
                pos = positions[rows]
                signal = bt.make_signal(
                    prob[rows], market.atr_pct[pos], params["k"], threshold / 1e4, side
                )
                _, _, rets = bt.simulate(
                    signal, outcome.long_ret[pos], outcome.short_ret[pos], outcome.offset[pos], cost
                )
                total += float(rets.sum())
                trades += len(rets)
            if trades >= min_trades and total > best["inner_pnl"]:
                best = {
                    "threshold_bp": threshold,
                    "side": side,
                    "inner_pnl": total,
                    "trades": trades,
                }
    return best


def evaluate_period_model(
    market: Market, period: str, model: str, cost: float, min_trades: int
) -> list[dict[str, Any]]:
    out = OUT / period / model
    meta = json.loads((out / "meta.json").read_text(encoding="utf-8"))
    params = meta["params"]
    oof = np.load(out / "oof_best.npz")
    preds = pd.read_parquet(out / "test_predictions.parquet")
    outcome = market.outcomes[(params["k"], params["horizon"])]
    windows = outer_windows(market, PERIODS[period])
    days = pd.date_range(
        market.index[windows[0][0]].normalize(), market.index[windows[-1][1] - 1].normalize()
    )
    rows = []
    oof_slices = asset_slices(market, oof["pos"])
    for a, asset in enumerate(ASSETS):
        sl = oof_slices[a]
        rule = calibrate_rule(
            oof["prob"][sl], oof["fold"][sl], oof["pos"][sl], market, params, cost, min_trades
        )
        for seed, group in preds.groupby("seed"):
            group = group[group["pos"] // market.n == a].sort_values("pos")
            pos = group["pos"].to_numpy()
            prob = group[["p_short", "p_flat", "p_long"]].to_numpy()
            if rule["trades"] == 0:
                signal = np.zeros(len(pos), dtype=np.int64)
            else:
                signal = bt.make_signal(
                    prob, market.atr_pct[pos], params["k"], rule["threshold_bp"] / 1e4, rule["side"]
                )
            entries, sides, rets = bt.simulate(
                signal, outcome.long_ret[pos], outcome.short_ret[pos], outcome.offset[pos], cost
            )
            times = market.index[pos[entries] % market.n].normalize()
            daily = (
                pd.Series(rets, index=times).groupby(level=0).sum().reindex(days, fill_value=0.0)
            )
            rows.append(
                {
                    "period": period,
                    "model": model,
                    "asset": asset,
                    "seed": int(seed),
                    "cost": cost,
                    "min_trades": min_trades,
                    "log_pnl": float(rets.sum()),
                    "trades": int(len(rets)),
                    "long_share": float((sides > 0).mean()) if len(sides) else np.nan,
                    "win_rate": float((rets > 0).mean()) if len(rets) else np.nan,
                    "rule_threshold_bp": rule["threshold_bp"],
                    "rule_side": rule["side"] if rule["trades"] else "none",
                    "inner_pnl": rule["inner_pnl"],
                    "daily": daily,
                }
            )
    return rows


def buy_and_hold(market: Market, period: str) -> dict[str, float]:
    windows = outer_windows(market, PERIODS[period])
    first, last = windows[0][0], windows[-1][1] - 1
    out = {}
    for a, asset in enumerate(ASSETS):
        close = market.close[a * market.n : (a + 1) * market.n]
        out[asset] = float(np.log(close[last] / close[first]))
    return out


def barrier_aucs(market: Market, params: dict[str, Any], folder: Path) -> tuple[float, float]:
    """Test AUC of barrier hit (1 - p_flat) and of direction among hits (p_long - p_short)."""
    from sklearn.metrics import roc_auc_score

    preds = pd.read_parquet(folder / "test_predictions.parquet")
    label = market.outcomes[(params["k"], params["horizon"])].label[preds["pos"].to_numpy()]
    ok = np.isfinite(label)
    preds, label = preds[ok], label[ok]
    hit_auc = roc_auc_score(label != 0, 1.0 - preds["p_flat"])
    hits = label != 0
    direction_auc = roc_auc_score(
        label[hits] > 0, (preds["p_long"] - preds["p_short"]).to_numpy()[hits]
    )
    return float(hit_auc), float(direction_auc)


def analyze() -> None:
    market = load_market()
    target = REPORT
    target.mkdir(parents=True, exist_ok=True)
    rows = []
    for period in PERIODS:
        for model in MODELS:
            if not (OUT / period / model / "meta.json").exists():
                log(f"skip {period} {model}")
                continue
            for cost in COSTS:
                for min_trades in MIN_TRADES_GRID:
                    rows.extend(evaluate_period_model(market, period, model, cost, min_trades))
    results = pd.DataFrame(rows)
    daily = results.pop("daily")
    results.to_csv(target / "results_by_seed.csv", index=False)

    keys = ["period", "model", "asset", "cost", "min_trades"]
    by_asset = results.groupby(keys, as_index=False).agg(
        log_pnl=("log_pnl", "mean"),
        log_pnl_std=("log_pnl", "std"),
        trades=("trades", "mean"),
        win_rate=("win_rate", "mean"),
        rule_side=("rule_side", "first"),
        rule_threshold_bp=("rule_threshold_bp", "first"),
    )
    by_asset["return_pct"] = np.expm1(by_asset["log_pnl"]) * 100
    by_asset.to_csv(target / "results_by_asset.csv", index=False)

    # Equal capital in the four assets; seeds averaged.
    portfolio = by_asset.groupby(["period", "model", "cost", "min_trades"], as_index=False).agg(
        log_pnl=("log_pnl", "mean"), trades=("trades", "sum")
    )
    portfolio["return_pct"] = np.expm1(portfolio["log_pnl"]) * 100
    portfolio.to_csv(target / "portfolio.csv", index=False)
    hold = pd.DataFrame({p: buy_and_hold(market, p) for p in PERIODS}).T
    hold["portfolio"] = hold.mean(axis=1)
    (np.expm1(hold) * 100).to_csv(target / "buy_and_hold_pct.csv")

    main = portfolio[(portfolio["cost"] == COST) & (portfolio["min_trades"] == MIN_TRADES)]
    table = main.pivot(index="model", columns="period", values="return_pct")
    table["4y_compound_%"] = (
        np.expm1(main.pivot(index="model", columns="period", values="log_pnl").sum(axis=1)) * 100
    )
    present = [p for p in PERIODS if p in table.columns]
    table["profitable_years"] = (table[present] > 0).sum(axis=1)
    table.to_csv(target / "main_portfolio_returns.csv")

    sens = portfolio.groupby(["model", "cost", "min_trades"], as_index=False).agg(
        log_pnl=("log_pnl", "sum"),
        profitable_years=("return_pct", lambda s: int((s > 0).sum())),
    )
    sens["4y_compound_%"] = np.expm1(sens["log_pnl"]) * 100
    sens.to_csv(target / "sensitivity.csv", index=False)

    # Significance: daily returns over all four test years, seeds averaged.
    results["daily"] = daily
    series: dict[str, pd.Series] = {}
    main_rows = results[(results["cost"] == COST) & (results["min_trades"] == MIN_TRADES)]
    for (model, asset), group in main_rows.groupby(["model", "asset"]):
        per_period = [
            pd.concat(list(g["daily"]), axis=1).mean(axis=1) for _, g in group.groupby("period")
        ]
        series[f"{model}:{asset}"] = pd.concat(per_period).sort_index()
    for model in MODELS:
        legs = [s for name, s in series.items() if name.startswith(model + ":")]
        if legs:
            series[f"{model}:portfolio"] = pd.concat(legs, axis=1).mean(axis=1)
    matrix = pd.DataFrame(series).fillna(0.0)
    test = bt.bootstrap_mean_test(matrix.to_numpy(), mean_block=10.0, draws=5000, seed=0)
    p = np.asarray(test["p_value"])
    sig = pd.DataFrame(
        {
            "mean_daily_bp": np.asarray(test["mean"]) * 1e4,
            "annualised_%": np.expm1(np.asarray(test["mean"]) * 365) * 100,
            "days": len(matrix),
            "p_value": p,
            "p_holm": bt.holm(p),
            "p_bh": bt.benjamini_hochberg(p),
        },
        index=matrix.columns,
    ).sort_values("p_value")
    sig.attrs["reality_check_p"] = test["reality_check_p"]
    sig.to_csv(target / "significance.csv")
    (target / "reality_check.json").write_text(
        json.dumps({"strategies": len(matrix.columns), "reality_check_p": test["reality_check_p"]}),
        encoding="utf-8",
    )

    skill_rows = []
    for period in PERIODS:
        for model in MODELS:
            path = OUT / period / model / "meta.json"
            if path.exists():
                meta = json.loads(path.read_text(encoding="utf-8"))
                test_skill = float(np.mean([w["test_skill"] for w in meta["windows"]]))
                hit_auc, direction_auc = barrier_aucs(market, meta["params"], path.parent)
                skill_rows.append(
                    {
                        "period": period,
                        "model": model,
                        "inner_skill": meta["inner_skill"],
                        "test_skill": test_skill,
                        "hit_auc": hit_auc,
                        "direction_auc": direction_auc,
                        "features": meta["params"]["features"],
                        "k": meta["params"]["k"],
                        "horizon": meta["params"]["horizon"],
                        "train_years": meta["params"]["train_years"],
                        "minutes": meta["seconds"] / 60,
                    }
                )
    pd.DataFrame(skill_rows).to_csv(target / "skill.csv", index=False)

    with pd.option_context("display.width", 220, "display.max_columns", 30):
        print("portfolio return %, cost 0.24%, min trades 20\n", table.round(1).to_string())
        print("\nbuy & hold %\n", (np.expm1(hold) * 100).round(1).to_string())
        print("\nsignificance (top 10)\n", sig.head(10).round(4).to_string())
        print("\nreality check p =", round(float(test["reality_check_p"]), 4))
        print("\nskill\n", pd.DataFrame(skill_rows).round(4).to_string())


def time_one(model: str) -> None:
    import optuna

    market = load_market()
    start = outer_windows(market, PERIODS["2025-26"])[0][0]
    fold_start = inner_folds(start)[0][0]
    study = optuna.create_study(sampler=optuna.samplers.RandomSampler(seed=3))
    for _ in range(3):
        trial = study.ask()
        params = suggest(trial, model)
        began = time.perf_counter()
        prob, info = fit_predict(
            model, params, market, fold_start, pooled(market, fold_start, fold_start + 2184)
        )
        log(f"{model} fit {time.perf_counter() - began:.0f}s {info} {params}")
        study.tell(trial, 0.0)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["run", "analyze", "time"])
    parser.add_argument("--model", choices=MODELS)
    parser.add_argument("--period", choices=list(PERIODS))
    args = parser.parse_args()
    import torch

    torch.set_num_threads(int(os.environ.get("BAKEOFF_THREADS", "2")))
    if args.command == "run":
        run_model(args.model, args.period)
    elif args.command == "time":
        time_one(args.model)
    else:
        analyze()


if __name__ == "__main__":
    main()

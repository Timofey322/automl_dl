"""Does a CatBoost direction model add anything to the 3-point regression?

The regression predicts the next three hourly closes. Here the same three hours are a
classification target. The barrier is the causal Wilder ATR(14), as a percent of price.
It is the average true range, and it is known at time t.

- up, if the close three hours later is higher by at least that ATR;
- down, if it is lower by at least that ATR;
- flat, if the close did not travel one ATR.

CatBoost is trained on recent returns, the ATR and the hour. A second model gets the
three PatchTST forecasts as extra features. A third rule trades only when that model
and the sign of the regression agree.

The number of trees is not an Optuna parameter. Each trial may grow up to 800 trees and
stops when validation logloss stops falling. A separate timing run compares that with
putting the tree count in the same grid as the other parameters.

The validation half-year chooses parameters and the trade threshold. The test year is
scored once.

Usage:
    python scripts/atr_catboost.py
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import next3_dl as base
import numpy as np
import pandas as pd
import patchtst_tune as pt
from catboost import CatBoostClassifier
from sklearn.metrics import log_loss

OUT = Path("reports/atr_catboost")
ATR_PERIOD = 14
HORIZON = base.STEPS
TUNE_TRIALS = 20
TREE_CAP = 800
EARLY = 40
COST = 0.0004  # 4 bp round trip, charged when a trade is opened
CLASSES = np.array([-1, 0, 1])


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def wilder(tr: np.ndarray) -> np.ndarray:
    return (
        pd.Series(tr)
        .ewm(alpha=1 / ATR_PERIOD, adjust=False, min_periods=ATR_PERIOD)
        .mean()
        .to_numpy()
    )


def market_frame(data: base.Data) -> pd.DataFrame:
    """One row per asset-hour, indexed like the regression panel."""
    closes = pd.DataFrame(
        {a: pd.read_parquet(f"data/raw/{a}-USDT/1h.parquet")["close"] for a in base.ASSETS}
    ).dropna()
    closes.index = pd.to_datetime(closes.index, utc=True)
    if len(closes) != data.t_count:
        raise RuntimeError("close panel does not match the regression panel")
    high = pd.DataFrame(
        {a: pd.read_parquet(f"data/raw/{a}-USDT/1h.parquet")["high"] for a in base.ASSETS}
    ).reindex(closes.index)
    low = pd.DataFrame(
        {a: pd.read_parquet(f"data/raw/{a}-USDT/1h.parquet")["low"] for a in base.ASSETS}
    ).reindex(closes.index)
    volume = pd.DataFrame(
        {a: pd.read_parquet(f"data/raw/{a}-USDT/1h.parquet")["volume"] for a in base.ASSETS}
    ).reindex(closes.index)
    parts = []
    for asset in base.ASSETS:
        close = closes[asset].to_numpy(np.float64)
        prev = np.r_[np.nan, close[:-1]]
        tr = np.nanmax(
            np.vstack(
                [
                    high[asset].to_numpy() - low[asset].to_numpy(),
                    np.abs(high[asset].to_numpy() - prev),
                    np.abs(low[asset].to_numpy() - prev),
                ]
            ),
            axis=0,
        )
        atr = wilder(tr)
        atr_long = (
            pd.Series(atr).ewm(span=ATR_PERIOD * 24, min_periods=ATR_PERIOD).mean().to_numpy()
        )
        barrier = atr / close
        future = np.full(len(close), np.nan)
        future[:-HORIZON] = close[HORIZON:] / close[:-HORIZON] - 1
        label = np.full(len(close), np.nan)
        ok = np.isfinite(future) & np.isfinite(barrier)
        label[ok & (future >= barrier)] = 1
        label[ok & (future <= -barrier)] = -1
        label[ok & (np.abs(future) < barrier)] = 0
        log_close = np.log(close)
        vol = (
            pd.Series(np.r_[np.nan, np.diff(log_close)])
            .ewm(span=168, min_periods=168)
            .std()
            .to_numpy()
        )
        vol_rel = pd.Series(volume[asset]).rolling(24).mean().to_numpy()
        frame = pd.DataFrame(
            {
                "asset": asset,
                "time": closes.index,
                "t": np.arange(len(close)),
                "ret_1": pd.Series(log_close).diff(1),
                "ret_3": pd.Series(log_close).diff(3),
                "ret_6": pd.Series(log_close).diff(6),
                "ret_12": pd.Series(log_close).diff(12),
                "ret_24": pd.Series(log_close).diff(24),
                "ret_48": pd.Series(log_close).diff(48),
                "atr_pct": barrier,
                "atr_slow": atr / atr_long,
                "vol": vol,
                "volume_rel": np.log(volume[asset].to_numpy() / vol_rel),
                "hour_sin": np.sin(2 * np.pi * closes.index.hour / 24),
                "hour_cos": np.cos(2 * np.pi * closes.index.hour / 24),
                "future": future,
                "label": label,
            }
        )
        parts.append(frame)
    return pd.concat(parts, ignore_index=True)


PRICE_FEATURES = [
    "ret_1",
    "ret_3",
    "ret_6",
    "ret_12",
    "ret_24",
    "ret_48",
    "atr_pct",
    "atr_slow",
    "vol",
    "volume_rel",
    "hour_sin",
    "hour_cos",
]
PATCH_FEATURES = ["p1", "p2", "p3"]


def regression_forecasts(data: base.Data) -> np.ndarray:
    """Mean forecast of three seeds, shaped [asset, time, 3]. Skips if already saved."""
    path = OUT / "patch_pred.npy"
    if path.exists():
        return np.load(path)
    config = json.loads((Path("reports/patchtst") / "config.json").read_text(encoding="utf-8"))
    params = config["config"]
    acc = np.zeros((len(base.ASSETS), data.t_count, HORIZON), dtype=np.float64)
    for seed in base.SEEDS:
        started = time.perf_counter()
        net, score, epoch, _hist = pt.fit(data, params, seed)
        elapsed = time.perf_counter() - started
        log(f"patchtst seed {seed} val {score:+.5f} epoch {epoch} in {elapsed:.0f}s")
        for rows in data.rows.values():
            pred = base.predict(net, data, rows, params)
            asset = rows // data.t_count
            t = rows % data.t_count
            acc[asset, t] += pred
        del net
    acc /= len(base.SEEDS)
    np.save(path, acc)
    return acc


def attach_forecasts(frame: pd.DataFrame, pred: np.ndarray) -> pd.DataFrame:
    asset_id = frame["asset"].map({name: i for i, name in enumerate(base.ASSETS)}).to_numpy()
    got = pred[asset_id, frame["t"].to_numpy()]
    out = frame.copy()
    out["p1"] = got[:, 0]
    out["p2"] = got[:, 1]
    out["p3"] = got[:, 2]
    return out


def split_of(data: base.Data) -> dict[str, np.ndarray]:
    """Boolean masks over the long frame, in asset-major time order."""
    masks = {}
    for name, rows in data.rows.items():
        keep = np.zeros(len(base.ASSETS) * data.t_count, dtype=bool)
        keep[rows] = True
        masks[name] = keep
    return masks


def xy(frame: pd.DataFrame, columns: list[str]) -> tuple[np.ndarray, np.ndarray]:
    y = frame["label"].to_numpy()
    # Encode down/flat/up as 0/1/2.
    encoded = np.full(len(y), -1, dtype=int)
    encoded[y == -1] = 0
    encoded[y == 0] = 1
    encoded[y == 1] = 2
    return frame[columns].to_numpy(np.float32), encoded


def fit_model(
    params: dict[str, float],
    train: tuple[np.ndarray, np.ndarray],
    valid: tuple[np.ndarray, np.ndarray],
    *,
    early: bool,
    iterations: int,
) -> CatBoostClassifier:
    model = CatBoostClassifier(
        loss_function="MultiClass",
        eval_metric="MultiClass",
        iterations=iterations,
        learning_rate=params["lr"],
        depth=int(params["depth"]),
        l2_leaf_reg=params["l2"],
        random_strength=params["random_strength"],
        min_data_in_leaf=int(params["min_data"]),
        auto_class_weights="Balanced",
        random_seed=0,
        verbose=False,
        allow_writing_files=False,
        thread_count=-1,
        use_best_model=early,
        **({"early_stopping_rounds": EARLY} if early else {}),
    )
    model.fit(train[0], train[1], eval_set=valid)
    return model


def suggest(trial: object) -> dict[str, float]:
    return {
        "depth": int(trial.suggest_int("depth", 4, 8)),
        "lr": float(trial.suggest_float("lr", 0.02, 0.25, log=True)),
        "l2": float(trial.suggest_float("l2", 0.3, 30.0, log=True)),
        "random_strength": float(trial.suggest_float("random_strength", 0.0, 3.0)),
        "min_data": int(trial.suggest_int("min_data", 10, 200, log=True)),
    }


def tune(
    train: tuple[np.ndarray, np.ndarray], valid: tuple[np.ndarray, np.ndarray], name: str
) -> dict:
    import optuna

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    rows: list[dict[str, float]] = []

    def objective(trial: object) -> float:
        params = suggest(trial)
        started = time.perf_counter()
        model = fit_model(params, train, valid, early=True, iterations=TREE_CAP)
        loss = float(log_loss(valid[1], model.predict_proba(valid[0])))
        trees = int(model.tree_count_)
        rows.append(
            {
                **params,
                "val_logloss": loss,
                "trees": trees,
                "seconds": time.perf_counter() - started,
            }
        )
        spent = rows[-1]["seconds"]
        log(f"{name} t{trial.number:02d} logloss {loss:.4f} trees {trees} in {spent:.0f}s")
        return loss

    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=0))
    study.optimize(objective, n_trials=TUNE_TRIALS)
    pd.DataFrame(rows).to_csv(OUT / f"trials_{name}.csv", index=False)
    return suggest_from_best(study.best_params)


def suggest_from_best(params: dict[str, float]) -> dict[str, float]:
    return {
        "depth": int(params["depth"]),
        "lr": float(params["lr"]),
        "l2": float(params["l2"]),
        "random_strength": float(params["random_strength"]),
        "min_data": int(params["min_data"]),
    }


def sides(proba: np.ndarray, tau: float) -> np.ndarray:
    """Trade the most likely direction when its probability clears tau. Flat stays out."""
    pred = proba.argmax(axis=1)
    conf = proba[np.arange(len(proba)), pred]
    side = np.zeros(len(pred), dtype=np.int8)
    side[pred == 0] = -1
    side[pred == 2] = 1
    side[conf < tau] = 0
    return side


def pnl_of(side: np.ndarray, future: np.ndarray, cost: float) -> np.ndarray:
    return side * future - cost * (side != 0)


def choose_tau(proba: np.ndarray, future: np.ndarray, phase: np.ndarray) -> float:
    best_tau, best_score = 0.34, -np.inf
    for tau in np.linspace(0.34, 0.75, 21):
        side = sides(proba, float(tau))
        take = (phase == 0) & (side != 0)
        if int(take.sum()) < 80:
            continue
        score = float(pnl_of(side[take], future[take], 0.0).mean())
        if score > best_score:
            best_tau, best_score = float(tau), score
    return best_tau


def pack(name: str, side: np.ndarray, frame: pd.DataFrame) -> list[dict[str, float]]:
    rows = []
    future = frame["future"].to_numpy()
    phase = frame["t"].to_numpy() % HORIZON
    for cost, cost_name in ((0.0, "gross"), (COST, "net_4bp")):
        for phase_name, mask in (
            ("phase0", phase == 0),
            ("all_phases", np.ones(len(frame), dtype=bool)),
        ):
            take = mask & (side != 0)
            got = pnl_of(side[take], future[take], cost)
            rows.append(
                {
                    "model": name,
                    "cost": cost_name,
                    "sample": phase_name,
                    "trades": int(take.sum()),
                    "mean_bp": float(got.mean() * 1e4) if len(got) else np.nan,
                    "se_bp": float(got.std() / np.sqrt(len(got)) * 1e4) if len(got) else np.nan,
                    "total_bp": float(got.sum() * 1e4) if len(got) else np.nan,
                    "hit_rate": float((np.sign(future[take]) == side[take]).mean())
                    if len(got)
                    else np.nan,
                }
            )
    return rows


def tree_grid_vs_early(
    train: tuple[np.ndarray, np.ndarray], valid: tuple[np.ndarray, np.ndarray]
) -> pd.DataFrame:
    """Same six parameter sets. Either the tree count is a grid point, or early stopping."""
    rng = np.random.default_rng(0)
    rows = []
    for i in range(6):
        params = {
            "depth": int(rng.choice([4, 6, 8])),
            "lr": float(np.exp(rng.uniform(np.log(0.03), np.log(0.2)))),
            "l2": float(np.exp(rng.uniform(np.log(1.0), np.log(20.0)))),
            "random_strength": float(rng.uniform(0.0, 2.0)),
            "min_data": int(rng.choice([20, 50, 100])),
        }
        for mode, iterations, early in (
            ("early", TREE_CAP, True),
            ("grid_150", 150, False),
            ("grid_400", 400, False),
            ("grid_800", 800, False),
        ):
            started = time.perf_counter()
            model = fit_model(params, train, valid, early=early, iterations=iterations)
            loss = float(log_loss(valid[1], model.predict_proba(valid[0])))
            rows.append(
                {
                    "config": i,
                    "mode": mode,
                    "val_logloss": loss,
                    "trees": int(model.tree_count_),
                    "seconds": time.perf_counter() - started,
                    **params,
                }
            )
            log(f"trees {mode} cfg {i} logloss {loss:.4f} trees {model.tree_count_}")
    return pd.DataFrame(rows)


def run() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    data = base.load()
    frame = market_frame(data)
    pred = regression_forecasts(data)
    frame = attach_forecasts(frame, pred)
    masks = split_of(data)
    # The long frame is asset-major and matches data.rows, which index asset * T + t.
    # Frame order is asset-major, the same indexing as data.rows. Do not sort by name.
    usable = frame["label"].notna() & np.isfinite(frame[PRICE_FEATURES + PATCH_FEATURES]).all(
        axis=1
    )
    log(
        "labels "
        + str(frame.loc[usable, "label"].value_counts(normalize=True).round(3).to_dict())
        + f", median ATR {frame['atr_pct'].median() * 100:.2f}%"
    )
    groups = {
        "price": PRICE_FEATURES,
        "price_patch": PRICE_FEATURES + PATCH_FEATURES,
    }
    parts = {}
    for name, columns in groups.items():
        parts[name] = {
            split: xy(frame.loc[masks[split] & usable.to_numpy(), :], columns)
            for split in ("train", "val", "test")
        }
    summary: dict[str, object] = {}
    models: dict[str, CatBoostClassifier] = {}
    for name in groups:
        params = tune(parts[name]["train"], parts[name]["val"], name)
        model = fit_model(
            params, parts[name]["train"], parts[name]["val"], early=True, iterations=TREE_CAP
        )
        models[name] = model
        summary[name] = {
            **params,
            "trees": int(model.tree_count_),
            "val_logloss": float(
                log_loss(parts[name]["val"][1], model.predict_proba(parts[name]["val"][0]))
            ),
        }
        log(
            f"{name} final trees {model.tree_count_} val logloss {summary[name]['val_logloss']:.4f}"
        )

    val_frame = frame.loc[masks["val"] & usable.to_numpy()].reset_index(drop=True)
    test_frame = frame.loc[masks["test"] & usable.to_numpy()].reset_index(drop=True)
    rows: list[dict[str, float]] = []
    curves = []
    for name, model in models.items():
        proba_val = model.predict_proba(parts[name]["val"][0])
        tau = choose_tau(
            proba_val, val_frame["future"].to_numpy(), val_frame["t"].to_numpy() % HORIZON
        )
        side = sides(model.predict_proba(parts[name]["test"][0]), tau)
        rows.extend(pack(name, side, test_frame))
        summary[name]["tau"] = tau
        log(f"{name} tau {tau:.2f}")
        curves.append(
            pd.DataFrame(
                {
                    "model": name,
                    "t": test_frame["t"].to_numpy(),
                    "pnl": pnl_of(side, test_frame["future"].to_numpy(), 0.0),
                }
            )
        )
    # Regression sign, and the sign only when the forecast itself exceeds one ATR.
    pred_ret = np.exp(test_frame["p3"].to_numpy() * test_frame["vol"].to_numpy()) - 1
    sign = np.sign(test_frame["p3"].to_numpy()).astype(np.int8)
    rows.extend(pack("patch_sign", sign, test_frame))
    reaches = np.where(np.abs(pred_ret) >= test_frame["atr_pct"].to_numpy(), sign, 0)
    rows.extend(pack("patch_reaches_atr", reaches, test_frame))
    agreed = sides(
        models["price_patch"].predict_proba(parts["price_patch"]["test"][0]),
        summary["price_patch"]["tau"],
    )
    agreed = np.where(agreed == sign, agreed, 0).astype(np.int8)
    rows.extend(pack("agree", agreed, test_frame))
    curves.append(
        pd.DataFrame(
            {
                "model": "patch_sign",
                "t": test_frame["t"].to_numpy(),
                "pnl": pnl_of(sign, test_frame["future"].to_numpy(), 0.0),
            }
        )
    )
    curves.append(
        pd.DataFrame(
            {
                "model": "agree",
                "t": test_frame["t"].to_numpy(),
                "pnl": pnl_of(agreed, test_frame["future"].to_numpy(), 0.0),
            }
        )
    )
    summary["patch_reaches_atr_share"] = float((reaches != 0).mean())
    summary["median_abs_forecast_pct"] = float(np.median(np.abs(pred_ret)) * 100)
    summary["median_atr_pct"] = float(test_frame["atr_pct"].median() * 100)

    table = pd.DataFrame(rows)
    table.to_csv(OUT / "test_pnl.csv", index=False)
    speed = tree_grid_vs_early(parts["price_patch"]["train"], parts["price_patch"]["val"])
    speed.to_csv(OUT / "tree_budget.csv", index=False)
    early = speed[speed["mode"] == "early"]
    grid = speed[speed["mode"] != "early"]
    summary["tree_compare"] = {
        "early_best_logloss": float(early["val_logloss"].min()),
        "early_seconds": float(early["seconds"].sum()),
        "grid_best_logloss": float(grid["val_logloss"].min()),
        "grid_seconds": float(grid["seconds"].sum()),
        "early_trees_median": float(early["trees"].median()),
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    plot(curves)
    log("done")
    print(table.round(2).to_string(index=False))
    print(json.dumps(summary["tree_compare"], indent=1))


def plot(curves: list[pd.DataFrame]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(10, 4))
    for curve in curves:
        phase = curve[curve["t"] % HORIZON == 0]
        equity = phase.groupby("t", sort=True)["pnl"].sum().cumsum() * 100
        ax.plot(equity.to_numpy(), label=str(curve["model"].iloc[0]))
    ax.axhline(0, color="k", lw=0.8)
    ax.set(
        xlabel="неперекрывающиеся трёхчасовые окна",
        ylabel="сумма доходностей, %",
        title="Тест, без комиссии",
    )
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "equity.png", dpi=120)
    plt.close(fig)


if __name__ == "__main__":
    run()

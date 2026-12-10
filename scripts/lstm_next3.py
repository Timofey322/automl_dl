"""LSTM regression: predict the next three closes of a series from its close price path.

Only close prices are used. The network sees the last ``window`` log returns of a
series, divided by a causal EWMA volatility, and predicts the cumulative log returns
to t+1, t+2 and t+3 in the same units; predictions are mapped back to prices as
``close_t * exp(pred * vol_t)``. The series of a universe are pooled, each keeps its
own calendar.

Split per series: the last ``test_days`` are the test, the ``val_days`` before them
are validation (early stopping and a small hyperparameter grid), everything earlier is
training; gaps of the target length separate the parts. Baselines on the same rows:
random walk (the price does not change), training drift, and ridge regression on the
same window. Differences to the random walk are tested with Diebold-Mariano.

Usage:
    python scripts/lstm_next3.py --universe macro_1d
"""

from __future__ import annotations

import argparse
import copy
import itertools
import json
import time
from dataclasses import dataclass
from math import erf, sqrt
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch import nn

STEPS = 3
CRYPTO = ("BTC", "ETH", "BNB", "SOL")
MACRO = ("SPX", "EURUSD", "GOLD", "BRENT")
HOURLY = {
    "vol_span": 168,
    "windows": (48, 168),
    "test_days": 365,
    "val_days": 90,
    "batch": 1024,
    "plot_last": 240,
    "plot_every": 12,
    "unit": "ч",
}
DAILY = {
    "vol_span": 60,
    "windows": (20, 60),
    "test_days": 3 * 365,
    "val_days": 365,
    "batch": 256,
    "plot_last": 90,
    "plot_every": 5,
    "unit": "дн",
}
UNIVERSES: dict[str, dict[str, Any]] = {
    "crypto_1h": {"files": {a: f"data/raw/{a}-USDT/1h.parquet" for a in CRYPTO}, **HOURLY},
    "crypto_1d": {"files": {a: f"data/raw/yahoo/{a}_1d.parquet" for a in CRYPTO}, **DAILY},
    "macro_1d": {"files": {a: f"data/raw/yahoo/{a}_1d.parquet" for a in MACRO}, **DAILY},
}
HIDDEN = (64, 128)
LAYERS = (1, 2)
LRS = (1e-3, 3e-4)
DROPOUT = 0.1
MAX_EPOCHS = 60
PATIENCE = 6
SEEDS = (0, 1, 2)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


@dataclass
class Data:
    names: list[str]
    times: list[pd.DatetimeIndex]
    starts: np.ndarray  # first global row of every series
    series: np.ndarray  # [N] series id of every global row
    close: np.ndarray  # [N]
    vol: np.ndarray  # [N]
    z: np.ndarray  # [N] normalised log returns
    target: np.ndarray  # [N, STEPS] normalised cumulative log returns


def load(cfg: dict[str, Any]) -> Data:
    names, times, closes, vols, zs, targets_, ids = [], [], [], [], [], [], []
    for i, (name, path) in enumerate(cfg["files"].items()):
        close = pd.read_parquet(path, columns=["close"])["close"].astype(float)
        close.index = pd.to_datetime(close.index, utc=True)
        close = close[close > 0].dropna()
        log_close = np.log(close.to_numpy())
        ret = np.concatenate([[np.nan], np.diff(log_close)])
        vol = pd.Series(ret).ewm(span=cfg["vol_span"], min_periods=cfg["vol_span"]).std()
        vol = vol.to_numpy()
        target = np.full((len(close), STEPS), np.nan)
        for k in range(1, STEPS + 1):
            target[:-k, k - 1] = (log_close[k:] - log_close[:-k]) / vol[:-k]
        names.append(name)
        times.append(pd.DatetimeIndex(close.index))
        closes.append(close.to_numpy())
        vols.append(vol)
        zs.append(np.clip(ret / vol, -10, 10))
        targets_.append(target)
        ids.append(np.full(len(close), i))
    lengths = np.array([len(c) for c in closes])
    return Data(
        names=names,
        times=times,
        starts=np.concatenate([[0], np.cumsum(lengths)[:-1]]),
        series=np.concatenate(ids),
        close=np.concatenate(closes),
        vol=np.concatenate(vols),
        z=np.nan_to_num(np.concatenate(zs)).astype(np.float32),
        target=np.concatenate(targets_),
    )


def split_rows(data: Data, cfg: dict[str, Any]) -> dict[str, np.ndarray]:
    parts: dict[str, list[np.ndarray]] = {"train": [], "val": [], "test": []}
    first = cfg["vol_span"] + max(cfg["windows"])
    for i, index in enumerate(data.times):
        n = len(index)
        test_start = int(index.searchsorted(index[-1] - pd.Timedelta(days=cfg["test_days"])))
        val_start = int(index.searchsorted(index[test_start] - pd.Timedelta(days=cfg["val_days"])))
        spans = {
            "train": np.arange(first, val_start - STEPS),
            "val": np.arange(val_start, test_start - STEPS),
            "test": np.arange(test_start, n - STEPS),
        }
        for name, local in spans.items():
            rows = data.starts[i] + local
            ok = np.isfinite(data.target[rows]).all(axis=1) & np.isfinite(data.vol[rows])
            parts[name].append(rows[ok])
    return {name: np.concatenate(rows) for name, rows in parts.items()}


def windows(data: Data, rows: np.ndarray, window: int) -> np.ndarray:
    return data.z[rows[:, None] + np.arange(-window + 1, 1)]


def targets(data: Data, rows: np.ndarray) -> np.ndarray:
    return data.target[rows].astype(np.float32)


class Net(nn.Module):
    def __init__(self, hidden: int, layers: int) -> None:
        super().__init__()
        self.lstm = nn.LSTM(
            1, hidden, layers, batch_first=True, dropout=DROPOUT if layers > 1 else 0.0
        )
        self.head = nn.Linear(hidden, STEPS)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x.unsqueeze(-1))
        return self.head(out[:, -1])


def predict(net: Net, x: np.ndarray) -> np.ndarray:
    net.eval()
    out = []
    with torch.no_grad():
        for chunk in torch.from_numpy(x).split(8192):
            out.append(net(chunk.to(DEVICE)).float().cpu().numpy())
    return np.concatenate(out)


def fit(
    params: dict[str, Any], data: Data, rows: dict[str, np.ndarray], batch: int, seed: int
) -> tuple[Net, float, int]:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    x_tr = torch.from_numpy(windows(data, rows["train"], params["window"])).to(DEVICE)
    y_tr = torch.from_numpy(targets(data, rows["train"])).to(DEVICE)
    x_val = windows(data, rows["val"], params["window"])
    y_val = targets(data, rows["val"])
    net = Net(params["hidden"], params["layers"]).to(DEVICE)
    optim = torch.optim.AdamW(net.parameters(), lr=params["lr"], weight_decay=1e-4)
    loss_fn = nn.MSELoss()
    best, best_state, best_epoch, bad = np.inf, None, 0, 0
    for epoch in range(1, MAX_EPOCHS + 1):
        net.train()
        order = torch.from_numpy(rng.permutation(len(x_tr))).to(DEVICE)
        for idx in order.split(batch):
            loss = loss_fn(net(x_tr[idx]), y_tr[idx])
            optim.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            optim.step()
        val = float(np.mean((predict(net, x_val) - y_val) ** 2))
        if val < best - 1e-6:
            best, best_state, best_epoch, bad = val, copy.deepcopy(net.state_dict()), epoch, 0
        else:
            bad += 1
            if bad >= PATIENCE:
                break
    assert best_state is not None
    net.load_state_dict(best_state)
    return net, best, best_epoch


def ridge(data: Data, rows: dict[str, np.ndarray], window: int) -> np.ndarray:
    from sklearn.linear_model import RidgeCV

    model = RidgeCV(alphas=np.logspace(-2, 4, 13))
    model.fit(windows(data, rows["train"], window), targets(data, rows["train"]))
    return model.predict(windows(data, rows["test"], window))


def diebold_mariano(loss_a: np.ndarray, loss_b: np.ndarray, lag: int) -> float:
    """Two-sided p-value of equal mean loss with a Newey-West variance (lag = horizon - 1)."""
    d = loss_a - loss_b
    centred = d - d.mean()
    var = np.mean(centred**2)
    for k in range(1, lag + 1):
        var += 2 * (1 - k / (lag + 1)) * np.mean(centred[k:] * centred[:-k])
    stat = d.mean() / sqrt(var / len(d))
    return float(2 * (1 - 0.5 * (1 + erf(abs(stat) / sqrt(2)))))


def evaluate(data: Data, rows: np.ndarray, preds: dict[str, np.ndarray]) -> pd.DataFrame:
    order = np.argsort(rows)
    vol = data.vol[rows][:, None]
    actual = targets(data, rows) * vol
    out = []
    for name, z in preds.items():
        pred = z * vol
        for k in range(STEPS):
            err = pred[:, k] - actual[:, k]
            rw_err = actual[:, k]
            moved = actual[:, k] != 0
            baseline = name == "random_walk"
            out.append(
                {
                    "model": name,
                    "step": f"t+{k + 1}",
                    "rmse_%": float(np.sqrt(np.mean(err**2)) * 100),
                    "mae_%": float(np.mean(np.abs(err)) * 100),
                    "r2_vs_random_walk": float(1 - np.mean(err**2) / np.mean(rw_err**2)),
                    "direction_acc": np.nan
                    if baseline
                    else float(np.mean(np.sign(pred[moved, k]) == np.sign(actual[moved, k]))),
                    "dm_p_vs_random_walk": np.nan
                    if baseline
                    else diebold_mariano((err**2)[order], (rw_err**2)[order], k),
                }
            )
    return pd.DataFrame(out)


def plot(data: Data, rows: np.ndarray, pred: np.ndarray, cfg: dict[str, Any], path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(len(data.names), 1, figsize=(13, 3.2 * len(data.names)))
    for i, ax in enumerate(np.atleast_1d(axes)):
        sel = np.flatnonzero(data.series[rows] == i)
        sel = sel[np.argsort(rows[sel])][-cfg["plot_last"] :]
        local = rows[sel] - data.starts[i]
        index = data.times[i]
        close = data.close[data.starts[i] : data.starts[i] + len(index)]
        span = slice(local[0], local[-1] + STEPS + 1)
        ax.plot(index[span], close[span], color="black", lw=1.2, label="цена")
        for j in range(0, len(local), cfg["plot_every"]):
            t = local[j]
            future = [index[t + k] for k in range(STEPS + 1)]
            values = [close[t], *(close[t] * np.exp(pred[sel[j]] * data.vol[rows[sel[j]]]))]
            ax.plot(
                future,
                values,
                color="tab:red",
                lw=1.2,
                marker=".",
                label=f"прогноз LSTM на 3 {cfg['unit']}" if j == 0 else None,
            )
        ax.set_title(f"{data.names[i]}, конец теста")
        ax.legend(loc="upper left")
    plt.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def run(universe: str) -> None:
    cfg = UNIVERSES[universe]
    out = Path("reports/lstm_next3") / universe
    out.mkdir(parents=True, exist_ok=True)
    data = load(cfg)
    rows = split_rows(data, cfg)
    test_from = {
        data.names[i]: str(
            data.times[i][
                rows["test"][data.series[rows["test"]] == i].min() - data.starts[i]
            ].date()
        )
        for i in range(len(data.names))
    }
    log(
        f"{universe} device={DEVICE} train={len(rows['train'])} val={len(rows['val'])} "
        f"test={len(rows['test'])} test from {test_from}"
    )

    grid = {"window": cfg["windows"], "hidden": HIDDEN, "layers": LAYERS, "lr": LRS}
    search = []
    for values in itertools.product(*grid.values()):
        params = dict(zip(grid, values, strict=True))
        began = time.perf_counter()
        _, val, epoch = fit(params, data, rows, cfg["batch"], seed=0)
        search.append(
            {**params, "val_mse": val, "epochs": epoch, "seconds": time.perf_counter() - began}
        )
        log(f"{params} val_mse={val:.5f} epoch={epoch}")
    search_df = pd.DataFrame(search).sort_values("val_mse")
    search_df.to_csv(out / "grid.csv", index=False)
    top = search_df.iloc[0]
    best = {
        "window": int(top["window"]),
        "hidden": int(top["hidden"]),
        "layers": int(top["layers"]),
        "lr": float(top["lr"]),
    }
    log(f"best {best}")

    x_test = windows(data, rows["test"], best["window"])
    lstm = np.mean(
        [predict(fit(best, data, rows, cfg["batch"], seed)[0], x_test) for seed in SEEDS], axis=0
    )
    drift = targets(data, rows["train"]).mean(axis=0)
    preds = {
        "random_walk": np.zeros_like(lstm),
        "train_drift": np.tile(drift, (len(lstm), 1)),
        "ridge": ridge(data, rows, best["window"]),
        "lstm": lstm,
    }
    metrics = evaluate(data, rows["test"], preds)
    metrics.to_csv(out / "test_metrics.csv", index=False)
    per_series = []
    for i, name in enumerate(data.names):
        sel = data.series[rows["test"]] == i
        m = evaluate(data, rows["test"][sel], {k: v[sel] for k, v in preds.items()})
        per_series.append(m.assign(series=name))
    pd.concat(per_series).to_csv(out / "test_metrics_by_series.csv", index=False)
    plot(data, rows["test"], lstm, cfg, out / "lstm_test_forecasts.png")
    (out / "config.json").write_text(
        json.dumps({"best": best, "seeds": SEEDS, "test_from": test_from}), encoding="utf-8"
    )
    with pd.option_context("display.width", 200):
        print(metrics.round(4).to_string(index=False))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--universe", choices=list(UNIVERSES), default="crypto_1h")
    run(parser.parse_args().universe)


if __name__ == "__main__":
    main()

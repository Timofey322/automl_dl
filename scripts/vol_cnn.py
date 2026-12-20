"""Volatility gate + CNN on chart images for the next move.

1. Volatility: HAR regression of the log realised volatility over the next ``future``
   steps on log realised volatility over the last 1, short, medium and long windows,
   fitted on the training part; compared with the naive "same as the last window".
2. Gate: a moment is "high volatility" when the forecast relative to the asset's
   long-run level is above the 70th percentile of the training moments.
3. CNN: the last ``window`` closes are drawn as a 2-channel 64-pixel-high chart (line
   and area under it) on the GPU; a 2D CNN trained on high-volatility moments predicts
   the direction of the move to t+1, t+2, t+3. Baselines on the same moments: logistic
   regression and a 1D CNN on the same normalised returns, and the same 2D CNN trained
   on all moments.

Split and data are those of ``lstm_next3.py`` (close prices only).

Usage:
    python scripts/vol_cnn.py --universe crypto_1h
"""

from __future__ import annotations

import argparse
import copy
import itertools
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from lstm_next3 import STEPS, UNIVERSES, Data, load, log, split_rows
from scipy.stats import binomtest
from sklearn.metrics import roc_auc_score
from torch import nn

VOL = {
    "crypto_1h": {"lags": (1, 24, 168, 720), "future": 24},
    "crypto_1d": {"lags": (1, 5, 22, 66), "future": 5},
    "macro_1d": {"lags": (1, 5, 22, 66), "future": 5},
}
GATE_QUANTILE = 0.7
HEIGHT = 64
WINDOWS = (32, 64)
WIDTHS = (16, 32)
LRS = (1e-3, 3e-4)
BATCH = 512
MAX_EPOCHS = 40
PATIENCE = 5
SEEDS = (0, 1, 2)
COSTS = (0.0, 0.0005, 0.0024)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ---------------------------------------------------------------- volatility


def realised(data: Data, cfg: dict[str, Any]) -> dict[str, np.ndarray]:
    """Past and future realised volatility per global row (NaN across series edges)."""
    log_close = np.log(data.close)
    ret = np.full(len(log_close), np.nan)
    ret[1:] = np.diff(log_close)
    ret[data.starts] = np.nan
    sq = np.nan_to_num(ret**2)
    csum = np.concatenate([[0.0], np.cumsum(sq)])
    n = len(ret)
    pos = np.arange(n)
    local = pos - data.starts[data.series]
    length = np.bincount(data.series)[data.series]
    out: dict[str, np.ndarray] = {"ret": ret}
    for lag in cfg["lags"]:
        ok = local >= lag
        value = np.full(n, np.nan)
        value[ok] = np.sqrt(csum[pos[ok] + 1] - csum[pos[ok] + 1 - lag])
        out[f"rv_{lag}"] = value
    fut = cfg["future"]
    ok = local + fut < length
    value = np.full(n, np.nan)
    value[ok] = np.sqrt(csum[pos[ok] + 1 + fut] - csum[pos[ok] + 1])
    out["rv_future"] = value
    return out


def har(
    rv: dict[str, np.ndarray], rows: dict[str, np.ndarray], cfg: dict[str, Any]
) -> tuple[dict[str, np.ndarray], pd.DataFrame, np.ndarray]:
    eps = 1e-6

    def design(r: np.ndarray) -> np.ndarray:
        cols = [np.log(rv[f"rv_{lag}"][r] / np.sqrt(lag) + eps) for lag in cfg["lags"]]
        return np.column_stack([np.ones(len(r)), *cols])

    fut = cfg["future"]
    target = {k: np.log(rv["rv_future"][r] / np.sqrt(fut) + eps) for k, r in rows.items()}
    coef = np.linalg.lstsq(design(rows["train"]), target["train"], rcond=None)[0]
    pred = {k: design(r) @ coef for k, r in rows.items()}
    naive = {k: np.log(rv[f"rv_{cfg['lags'][1]}"][r] / np.sqrt(cfg["lags"][1]) + eps)
             for k, r in rows.items()}
    y, p, b = target["test"], pred["test"], naive["test"]
    var = np.var(y)
    metrics = pd.DataFrame(
        [
            {
                "model": name,
                "r2_log_vol": float(1 - np.mean((y - f) ** 2) / var),
                "mae_log_vol": float(np.mean(np.abs(y - f))),
                "qlike": float(np.mean(np.exp(2 * (y - f)) - 2 * (y - f) - 1)),
                "corr": float(np.corrcoef(y, f)[0, 1]),
            }
            for name, f in (("har", p), ("naive_last_window", b))
        ]
    )
    return pred, metrics, coef


# ---------------------------------------------------------------- images


def chart_images(log_close: torch.Tensor, rows: torch.Tensor, window: int) -> torch.Tensor:
    """[B, 2, HEIGHT, window] chart of the last ``window`` closes: line and area under it."""
    idx = rows[:, None] + torch.arange(-window + 1, 1, device=rows.device)
    path = log_close[idx]
    low = path.min(dim=1, keepdim=True).values
    high = path.max(dim=1, keepdim=True).values
    y = (path - low) / (high - low + 1e-12) * (HEIGHT - 1)
    y = (HEIGHT - 1) - y.round()
    prev = torch.cat([y[:, :1], y[:, :-1]], dim=1)
    lo = torch.minimum(prev, y)[:, None, :]
    hi = torch.maximum(prev, y)[:, None, :]
    r = torch.arange(HEIGHT, device=rows.device, dtype=path.dtype)[None, :, None]
    line = ((r >= lo) & (r <= hi)).float()
    area = (r >= y[:, None, :]).float()
    return torch.stack([line, area], dim=1)


# ---------------------------------------------------------------- models


class Cnn2d(nn.Module):
    def __init__(self, width: int) -> None:
        super().__init__()

        def block(cin: int, cout: int) -> nn.Sequential:
            return nn.Sequential(
                nn.Conv2d(cin, cout, 3, padding=1),
                nn.BatchNorm2d(cout),
                nn.ReLU(),
                nn.Conv2d(cout, cout, 3, padding=1),
                nn.BatchNorm2d(cout),
                nn.ReLU(),
                nn.MaxPool2d(2),
            )

        self.features = nn.Sequential(block(2, width), block(width, 2 * width),
                                      block(2 * width, 4 * width))
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(0.3), nn.Linear(4 * width, STEPS))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(x).mean(dim=(2, 3), keepdim=True))


class Cnn1d(nn.Module):
    def __init__(self, width: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(1, width, 5, padding=2), nn.BatchNorm1d(width), nn.ReLU(),
            nn.Conv1d(width, 2 * width, 5, padding=2), nn.BatchNorm1d(2 * width), nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(2 * width, 4 * width, 5, padding=2), nn.BatchNorm1d(4 * width), nn.ReLU(),
            nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Dropout(0.3), nn.Linear(4 * width, STEPS),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x[:, None, :])


class Inputs:
    def __init__(self, data: Data, labels: np.ndarray) -> None:
        self.log_close = torch.from_numpy(np.log(data.close)).float().to(DEVICE)
        self.z = torch.from_numpy(data.z).to(DEVICE)
        self.labels = torch.from_numpy(labels.astype(np.float32)).to(DEVICE)

    def batch(self, kind: str, rows: torch.Tensor, window: int) -> torch.Tensor:
        if kind == "cnn2d":
            return chart_images(self.log_close, rows, window)
        idx = rows[:, None] + torch.arange(-window + 1, 1, device=rows.device)
        return self.z[idx]


def fit(
    kind: str, params: dict[str, Any], inputs: Inputs, train: np.ndarray, val: np.ndarray,
    seed: int
) -> tuple[nn.Module, float, int]:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net: nn.Module = (Cnn2d if kind == "cnn2d" else Cnn1d)(params["width"]).to(DEVICE)
    optim = torch.optim.AdamW(net.parameters(), lr=params["lr"], weight_decay=1e-4)
    loss_fn = nn.BCEWithLogitsLoss()
    train_t = torch.from_numpy(train).to(DEVICE)
    val_t = torch.from_numpy(val).to(DEVICE)
    best, best_state, best_epoch, bad = np.inf, None, 0, 0
    for epoch in range(1, MAX_EPOCHS + 1):
        net.train()
        for idx in torch.from_numpy(rng.permutation(len(train))).to(DEVICE).split(BATCH):
            rows = train_t[idx]
            loss = loss_fn(net(inputs.batch(kind, rows, params["window"])), inputs.labels[rows])
            optim.zero_grad(set_to_none=True)
            loss.backward()
            optim.step()
        val_loss = float(loss_fn(logits(net, kind, inputs, val_t, params["window"]),
                                 inputs.labels[val_t]))
        if val_loss < best - 1e-5:
            best, best_state, best_epoch, bad = val_loss, copy.deepcopy(net.state_dict()), epoch, 0
        else:
            bad += 1
            if bad >= PATIENCE:
                break
    assert best_state is not None
    net.load_state_dict(best_state)
    return net, best, best_epoch


def logits(
    net: nn.Module, kind: str, inputs: Inputs, rows: torch.Tensor, window: int
) -> torch.Tensor:
    net.eval()
    with torch.no_grad():
        return torch.cat([net(inputs.batch(kind, r, window)) for r in rows.split(4096)])


def train_model(
    kind: str, inputs: Inputs, train: np.ndarray, val: np.ndarray, test: np.ndarray
) -> tuple[np.ndarray, dict[str, Any], pd.DataFrame]:
    search = []
    for window, width, lr in itertools.product(WINDOWS, WIDTHS, LRS):
        params = {"window": window, "width": width, "lr": lr}
        began = time.perf_counter()
        _, loss, epoch = fit(kind, params, inputs, train, val, seed=0)
        search.append({**params, "val_loss": loss, "epoch": epoch,
                       "seconds": time.perf_counter() - began})
        log(f"{kind} {params} val_loss={loss:.5f} epoch={epoch}")
    grid = pd.DataFrame(search).sort_values("val_loss")
    top = grid.iloc[0]
    best = {"window": int(top["window"]), "width": int(top["width"]), "lr": float(top["lr"])}
    test_t = torch.from_numpy(test).to(DEVICE)
    probs = []
    for seed in SEEDS:
        net, _, _ = fit(kind, best, inputs, train, val, seed)
        probs.append(torch.sigmoid(logits(net, kind, inputs, test_t, best["window"])).cpu().numpy())
    return np.mean(probs, axis=0), best, grid


def logistic(data: Data, labels: np.ndarray, train: np.ndarray, test: np.ndarray) -> np.ndarray:
    from sklearn.linear_model import LogisticRegression

    window = max(WINDOWS)
    x = lambda r: data.z[r[:, None] + np.arange(-window + 1, 1)]  # noqa: E731
    out = []
    for k in range(STEPS):
        clf = LogisticRegression(C=0.01, max_iter=2000)
        clf.fit(x(train), labels[train, k])
        out.append(clf.predict_proba(x(test))[:, 1])
    return np.column_stack(out)


# ---------------------------------------------------------------- evaluation


def direction_metrics(prob: np.ndarray, labels: np.ndarray, prior: np.ndarray) -> list[dict]:
    out = []
    for k in range(STEPS):
        y, p = labels[:, k], np.clip(prob[:, k], 1e-6, 1 - 1e-6)
        correct = int(((p > 0.5) == (y > 0.5)).sum())
        ll = -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))
        ll0 = -np.mean(y * np.log(prior[k]) + (1 - y) * np.log(1 - prior[k]))
        out.append(
            {
                "step": f"t+{k + 1}",
                "accuracy": correct / len(y),
                "auc": float(roc_auc_score(y, p)),
                "log_loss_skill": float(1 - ll / ll0),
                "binom_p": float(binomtest(correct, len(y), 0.5).pvalue),
                "n": len(y),
            }
        )
    return out


def trade(data: Data, rows: np.ndarray, prob: np.ndarray, cost: float) -> dict[str, float]:
    """Hold the predicted t+3 direction for 3 steps, one position per series at a time."""
    log_close = np.log(data.close)
    rets, days = [], []
    for s in np.unique(data.series[rows]):
        sel = np.flatnonzero(data.series[rows] == s)
        sel = sel[np.argsort(rows[sel])]
        free = -1
        for i in sel:
            r = rows[i]
            if r < free:
                continue
            side = 1.0 if prob[i, STEPS - 1] > 0.5 else -1.0
            rets.append(side * (log_close[r + STEPS] - log_close[r]) - cost)
            days.append(r)
            free = r + STEPS
    rets_a = np.array(rets)
    return {
        "trades": len(rets_a),
        "mean_trade_bp": float(rets_a.mean() * 1e4),
        "win_rate": float((rets_a > 0).mean()),
        "total_log_return": float(rets_a.sum()),
        "return_pct_per_series": float(np.expm1(rets_a.sum() / len(np.unique(data.series[rows])))
                                       * 100),
    }


def save_examples(inputs: Inputs, rows: np.ndarray, prob: np.ndarray, labels: np.ndarray,
                  window: int, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    order = np.argsort(-np.abs(prob[:, -1] - 0.5))[:12]
    images = chart_images(inputs.log_close, torch.from_numpy(rows[order]).to(DEVICE), window)
    fig, axes = plt.subplots(2, 6, figsize=(15, 5.5))
    for ax, img, i in zip(axes.ravel(), images.cpu().numpy(), order, strict=True):
        ax.imshow(img[1] * 0.35 + img[0], cmap="gray_r", aspect="auto")
        guess = "вверх" if prob[i, -1] > 0.5 else "вниз"
        truth = "вверх" if labels[i, -1] > 0.5 else "вниз"
        ax.set_title(f"CNN: {guess} {prob[i, -1]:.2f}\nфакт: {truth}",
                     color="green" if guess == truth else "red", fontsize=9)
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle("Самые уверенные прогнозы CNN на t+3 в тесте (окно, которое видит сеть)")
    plt.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)


def run(universe: str) -> None:
    cfg = UNIVERSES[universe]
    vcfg = VOL[universe]
    out = Path("reports/vol_cnn") / universe
    out.mkdir(parents=True, exist_ok=True)
    data = load(cfg)
    split = split_rows(data, cfg)
    rv = realised(data, vcfg)
    log_close = np.log(data.close)
    n = len(data.close)
    labels = np.full((n, STEPS), np.nan)
    for k in range(1, STEPS + 1):
        labels[:-k, k - 1] = (log_close[k:] > log_close[:-k]).astype(float)
    local = np.arange(n) - data.starts[data.series]
    min_local = max(vcfg["lags"]) + max(WINDOWS)
    rows = {}
    for name, r in split.items():
        keep = (local[r] >= min_local) & np.isfinite(rv["rv_future"][r])
        keep &= np.isfinite(labels[r]).all(axis=1)
        for lag in vcfg["lags"]:
            keep &= np.isfinite(rv[f"rv_{lag}"][r])
        rows[name] = r[keep]

    vol_pred, vol_metrics, coef = har(rv, rows, vcfg)
    vol_metrics.to_csv(out / "volatility_metrics.csv", index=False)
    log(f"volatility on test:\n{vol_metrics.round(4).to_string(index=False)}")
    long_lag = max(vcfg["lags"])
    relative = {k: vol_pred[k] - np.log(rv[f"rv_{long_lag}"][r] / np.sqrt(long_lag) + 1e-6)
                for k, r in rows.items()}
    threshold = float(np.quantile(relative["train"], GATE_QUANTILE))
    gated = {k: rows[k][relative[k] > threshold] for k in rows}
    actual_high = rv["rv_future"][rows["test"]] / np.sqrt(vcfg["future"])
    realised_ratio = float(
        np.median(actual_high[relative["test"] > threshold])
        / np.median(actual_high[relative["test"] <= threshold])
    )
    log(f"gate: {len(gated['train'])}/{len(rows['train'])} train, "
        f"{len(gated['test'])}/{len(rows['test'])} test moments are high-vol; realised vol "
        f"in gated test moments is {realised_ratio:.2f}x the others")

    inputs = Inputs(data, np.nan_to_num(labels))
    prior = labels[gated["train"]].mean(axis=0)
    y_test = labels[gated["test"]]
    preds: dict[str, np.ndarray] = {}
    configs: dict[str, Any] = {}
    grids = []
    for kind in ("cnn2d", "cnn1d"):
        prob, best, grid = train_model(kind, inputs, gated["train"], gated["val"], gated["test"])
        preds[kind] = prob
        configs[kind] = best
        grids.append(grid.assign(model=kind))
    prob_all, best_all, grid_all = train_model(
        "cnn2d", inputs, rows["train"], rows["val"], rows["test"]
    )
    configs["cnn2d_all_moments"] = best_all
    grids.append(grid_all.assign(model="cnn2d_all_moments"))
    in_gate = np.isin(rows["test"], gated["test"])
    preds["cnn2d_all_moments"] = prob_all[in_gate]
    preds["logistic"] = logistic(data, labels, gated["train"], gated["test"])
    preds["always_prior"] = np.tile(prior, (len(gated["test"]), 1))
    pd.concat(grids).to_csv(out / "grid.csv", index=False)

    metric_rows, trade_rows = [], []
    for name, prob in preds.items():
        for m in direction_metrics(prob, y_test, prior):
            metric_rows.append({"model": name, "subset": "high_vol_test", **m})
        if name != "always_prior":
            for cost in COSTS:
                trade_rows.append({"model": name, "cost": cost,
                                   **trade(data, gated["test"], prob, cost)})
    all_prior = labels[rows["train"]].mean(axis=0)
    for m in direction_metrics(prob_all[~in_gate], labels[rows["test"][~in_gate]], all_prior):
        metric_rows.append({"model": "cnn2d_all_moments", "subset": "low_vol_test", **m})
    metrics = pd.DataFrame(metric_rows)
    trades = pd.DataFrame(trade_rows)
    metrics.to_csv(out / "direction_metrics.csv", index=False)
    trades.to_csv(out / "trading.csv", index=False)
    save_examples(inputs, gated["test"], preds["cnn2d"], y_test, configs["cnn2d"]["window"],
                  out / "cnn_examples.png")
    (out / "config.json").write_text(
        json.dumps({"configs": configs, "gate_threshold": threshold, "har_coef": coef.tolist(),
                    "realised_vol_ratio_gated": realised_ratio}),
        encoding="utf-8",
    )
    with pd.option_context("display.width", 200):
        print(metrics.round(4).to_string(index=False))
        print(trades.round(4).to_string(index=False))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--universe", choices=list(VOL), default="crypto_1h")
    run(parser.parse_args().universe)


if __name__ == "__main__":
    main()

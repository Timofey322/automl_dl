"""Which deep architecture predicts the next three hourly closes best?

Task: from the close-price history of BTC, ETH, BNB and SOL (hourly, pooled), predict
the cumulative log returns to t+1, t+2 and t+3. Targets are divided by a causal EWMA
volatility so that every hour weighs the same.

Metric: out-of-sample R² against the random walk (the price stays where it is),
``1 - SSE(model) / SSE(random walk)`` on normalised returns, averaged over the three
steps. Positive means better than "no change". MAE, direction accuracy and a
Diebold-Mariano test are reported alongside.

Stages (each saved to ``reports/next3_dl`` and skipped when its file exists):
1. baselines: random walk, training drift, ridge regression on the same window;
2. first models: MLP, LSTM, GRU, TCN, PatchTST with default settings;
3. tuning: Optuna, the same number of trials for every architecture, selected on the
   validation half-year;
4. data experiments on the best architecture: inputs, target scaling, loss, window,
   pooled assets vs BTC only;
5. scaling: amount of training data and model width.

Split: last 365 days test, 180 days before that validation, everything earlier train.

Usage:
    python scripts/next3_dl.py            # all stages
    python scripts/next3_dl.py --stage tune
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import time
from dataclasses import dataclass
from math import erf, sqrt
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch import nn

ASSETS = ("BTC", "ETH", "BNB", "SOL")
STEPS = 3
VOL_SPAN = 168
LONG_SPAN = 720
WARMUP = 1200
TEST_DAYS = 365
VAL_DAYS = 180
TRIALS = int(os.environ.get("NEXT3_TRIALS", "30"))
MAX_EPOCHS = 30
STEPS_PER_EPOCH = 300
PATIENCE = 4
SEEDS = (0, 1, 2)
ARCHS = ("mlp", "lstm", "gru", "tcn", "patchtst")
WINDOWS = (24, 48, 96, 168)
INPUTS = ("own", "vol", "cross")
OUT = Path("reports/next3_dl")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DEFAULT = {
    "window": 48,
    "inputs": "own",
    "loss": "mse",
    "target": "vol",
    "lr": 1e-3,
    "weight_decay": 1e-4,
    "dropout": 0.1,
    "batch": 512,
    "hidden": 64,
    "layers": 2,
    "patch": 8,
    "heads": 4,
    "train_fraction": 1.0,
    "assets": "all",
}


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


# ---------------------------------------------------------------- data


@dataclass
class Data:
    index: pd.DatetimeIndex
    t_count: int
    z: torch.Tensor  # [T, A] returns / vol
    vol_ratio: torch.Tensor  # [T, A] log(vol / long vol)
    calendar: torch.Tensor  # [T, 2]
    target: np.ndarray  # [A*T, STEPS] in vol units
    raw_scale: np.ndarray  # [A] train std of hourly returns
    vol: np.ndarray  # [A*T]
    rows: dict[str, np.ndarray]


def load() -> Data:
    closes = pd.DataFrame(
        {a: pd.read_parquet(f"data/raw/{a}-USDT/1h.parquet")["close"] for a in ASSETS}
    ).dropna()
    closes.index = pd.to_datetime(closes.index, utc=True)
    log_close = np.log(closes.to_numpy(np.float64))
    t_count = len(closes)
    ret = np.vstack([np.full((1, len(ASSETS)), np.nan), np.diff(log_close, axis=0)])
    vol = pd.DataFrame(ret).ewm(span=VOL_SPAN, min_periods=VOL_SPAN).std().to_numpy()
    long_vol = pd.DataFrame(ret).ewm(span=LONG_SPAN, min_periods=LONG_SPAN).std().to_numpy()
    z = np.nan_to_num(np.clip(ret / vol, -10, 10))
    vol_ratio = np.nan_to_num(np.log(vol / long_vol))
    hour = closes.index.hour.to_numpy()
    calendar = np.column_stack([np.sin(2 * np.pi * hour / 24), np.cos(2 * np.pi * hour / 24)])
    target = np.full((t_count, len(ASSETS), STEPS), np.nan)
    for k in range(1, STEPS + 1):
        target[:-k, :, k - 1] = (log_close[k:] - log_close[:-k]) / vol[:-k]
    index = closes.index
    test_start = int(index.searchsorted(index[-1] - pd.Timedelta(days=TEST_DAYS)))
    val_start = int(index.searchsorted(index[test_start] - pd.Timedelta(days=VAL_DAYS)))
    spans = {
        "train": np.arange(WARMUP, val_start - STEPS),
        "val": np.arange(val_start, test_start - STEPS),
        "test": np.arange(test_start, t_count - STEPS),
    }
    target_flat = target.transpose(1, 0, 2).reshape(-1, STEPS)
    vol_flat = vol.T.reshape(-1)
    rows = {}
    for name, times in spans.items():
        r = np.concatenate([a * t_count + times for a in range(len(ASSETS))])
        ok = np.isfinite(target_flat[r]).all(axis=1) & np.isfinite(vol_flat[r])
        rows[name] = r[ok]
    train_t = spans["train"]
    raw_scale = np.nanstd(ret[train_t], axis=0)

    def gpu(x: np.ndarray) -> torch.Tensor:
        return torch.from_numpy(x.astype(np.float32)).to(DEVICE)

    return Data(
        index=index,
        t_count=t_count,
        z=gpu(z),
        vol_ratio=gpu(vol_ratio),
        calendar=gpu(calendar),
        target=target_flat,
        raw_scale=raw_scale,
        vol=vol_flat,
        rows=rows,
    )


def channels(inputs: str) -> int:
    return {"own": 1, "vol": 4, "cross": 4 + len(ASSETS)}[inputs]


def batch_x(data: Data, rows: torch.Tensor, window: int, inputs: str) -> torch.Tensor:
    asset = rows // data.t_count
    t = rows % data.t_count
    idx = t[:, None] + torch.arange(-window + 1, 1, device=rows.device)
    own = data.z[idx, asset[:, None]]
    parts = [own]
    if inputs in ("vol", "cross"):
        parts += [data.vol_ratio[idx, asset[:, None]], data.calendar[idx, 0], data.calendar[idx, 1]]
    stacked = torch.stack(parts, dim=-1)
    if inputs == "cross":
        stacked = torch.cat([stacked, data.z[idx]], dim=-1)
    return stacked


# ---------------------------------------------------------------- models


class MLP(nn.Module):
    def __init__(self, p: dict[str, Any], c: int) -> None:
        super().__init__()
        h = p["hidden"] * 2
        layers: list[nn.Module] = [nn.Flatten(), nn.Linear(p["window"] * c, h), nn.GELU()]
        for _ in range(p["layers"] - 1):
            layers += [nn.Dropout(p["dropout"]), nn.Linear(h, h), nn.GELU()]
        layers += [nn.Dropout(p["dropout"]), nn.Linear(h, STEPS)]
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class RNN(nn.Module):
    def __init__(self, p: dict[str, Any], c: int, cell: str) -> None:
        super().__init__()
        cls = nn.LSTM if cell == "lstm" else nn.GRU
        self.rnn = cls(
            c,
            p["hidden"],
            p["layers"],
            batch_first=True,
            dropout=p["dropout"] if p["layers"] > 1 else 0.0,
        )
        self.head = nn.Linear(p["hidden"], STEPS)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.rnn(x)
        return self.head(out[:, -1])


class TCN(nn.Module):
    def __init__(self, p: dict[str, Any], c: int) -> None:
        super().__init__()
        h = p["hidden"]
        self.inp = nn.Conv1d(c, h, 1)
        self.blocks = nn.ModuleList()
        for i in range(p["layers"]):
            self.blocks.append(
                nn.Sequential(
                    nn.ConstantPad1d((2 * 2**i, 0), 0.0),
                    nn.Conv1d(h, h, 3, dilation=2**i),
                    nn.GELU(),
                    nn.Dropout(p["dropout"]),
                )
            )
        self.head = nn.Linear(h, STEPS)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.inp(x.transpose(1, 2))
        for block in self.blocks:
            y = y + block(y)
        return self.head(y[:, :, -1])


class PatchTST(nn.Module):
    def __init__(self, p: dict[str, Any], c: int) -> None:
        super().__init__()
        d = p["hidden"]
        self.patch = p["patch"]
        self.tokens = p["window"] // self.patch
        self.embed = nn.Linear(self.patch * c, d)
        self.pos = nn.Parameter(torch.randn(1, self.tokens, d) * 0.02)
        layer = nn.TransformerEncoderLayer(
            d, p["heads"], 2 * d, p["dropout"], batch_first=True, norm_first=True
        )
        self.encoder = nn.TransformerEncoder(layer, p["layers"], enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)
        self.head = nn.Linear(d, STEPS)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x[:, x.shape[1] - self.tokens * self.patch :]
        b, _, c = x.shape
        tokens = x.reshape(b, self.tokens, self.patch * c)
        y = self.encoder(self.embed(tokens) + self.pos)
        return self.head(self.norm(y).mean(dim=1))


def build(arch: str, p: dict[str, Any]) -> nn.Module:
    c = channels(p["inputs"])
    if arch == "mlp":
        return MLP(p, c)
    if arch in ("lstm", "gru"):
        return RNN(p, c, arch)
    if arch == "tcn":
        return TCN(p, c)
    return PatchTST(p, c)


# ---------------------------------------------------------------- training


def select_train(data: Data, p: dict[str, Any]) -> np.ndarray:
    rows = data.rows["train"]
    if p["assets"] != "all":
        rows = rows[rows // data.t_count == ASSETS.index(p["assets"])]
    if p["train_fraction"] < 1.0:
        t = rows % data.t_count
        cut = np.quantile(t, 1.0 - p["train_fraction"])
        rows = rows[t >= cut]
    return rows


def eval_rows(data: Data, name: str, p: dict[str, Any]) -> np.ndarray:
    rows = data.rows[name]
    if p["assets"] != "all":
        rows = rows[rows // data.t_count == ASSETS.index(p["assets"])]
    return rows


def scale_of(data: Data, rows: np.ndarray, p: dict[str, Any]) -> np.ndarray:
    """Factor that turns the vol-unit target into the training target for each row."""
    if p["target"] == "vol":
        return np.ones(len(rows))
    return data.vol[rows] / data.raw_scale[rows // data.t_count]


def predict(net: nn.Module, data: Data, rows: np.ndarray, p: dict[str, Any]) -> np.ndarray:
    net.eval()
    out = []
    with (
        torch.no_grad(),
        torch.autocast(DEVICE.type, dtype=torch.bfloat16, enabled=DEVICE.type == "cuda"),
    ):
        for chunk in torch.from_numpy(rows).to(DEVICE).split(8192):
            out.append(net(batch_x(data, chunk, p["window"], p["inputs"])).float().cpu().numpy())
    pred = np.concatenate(out)
    return pred / scale_of(data, rows, p)[:, None]


def fit(arch: str, p: dict[str, Any], data: Data, seed: int) -> tuple[nn.Module, float, int]:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    train = select_train(data, p)
    val = eval_rows(data, "val", p)
    y_train = torch.from_numpy(
        (data.target[train] * scale_of(data, train, p)[:, None]).astype(np.float32)
    ).to(DEVICE)
    train_t = torch.from_numpy(train).to(DEVICE)
    net = build(arch, p).to(DEVICE)
    optim = torch.optim.AdamW(net.parameters(), lr=p["lr"], weight_decay=p["weight_decay"])
    loss_fn: nn.Module = nn.MSELoss() if p["loss"] == "mse" else nn.HuberLoss(delta=1.0)
    best, best_state, best_epoch, bad = -np.inf, None, 0, 0
    for epoch in range(1, MAX_EPOCHS + 1):
        net.train()
        for _ in range(STEPS_PER_EPOCH):
            idx = torch.from_numpy(rng.integers(0, len(train), p["batch"])).to(DEVICE)
            with torch.autocast(DEVICE.type, dtype=torch.bfloat16, enabled=DEVICE.type == "cuda"):
                pred = net(batch_x(data, train_t[idx], p["window"], p["inputs"])).float()
            loss = loss_fn(pred, y_train[idx])
            optim.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            optim.step()
        score = r2_rw(predict(net, data, val, p), data.target[val]).mean()
        if score > best + 1e-6:
            best, best_state, best_epoch, bad = score, copy.deepcopy(net.state_dict()), epoch, 0
        else:
            bad += 1
            if bad >= PATIENCE:
                break
    assert best_state is not None
    net.load_state_dict(best_state)
    return net, float(best), best_epoch


# ---------------------------------------------------------------- metrics


def r2_rw(pred: np.ndarray, actual: np.ndarray) -> np.ndarray:
    return 1 - ((pred - actual) ** 2).sum(axis=0) / (actual**2).sum(axis=0)


def diebold_mariano(loss_a: np.ndarray, loss_b: np.ndarray, lag: int) -> float:
    d = loss_a - loss_b
    c = d - d.mean()
    var = np.mean(c**2)
    for k in range(1, lag + 1):
        var += 2 * (1 - k / (lag + 1)) * np.mean(c[k:] * c[:-k])
    stat = d.mean() / sqrt(var / len(d))
    return float(2 * (1 - 0.5 * (1 + erf(abs(stat) / sqrt(2)))))


def metrics(pred: np.ndarray, rows: np.ndarray, data: Data) -> dict[str, float]:
    actual = data.target[rows]
    order = np.argsort(rows)
    r2 = r2_rw(pred, actual)
    out: dict[str, float] = {"r2_rw_mean": float(r2.mean())}
    for k in range(STEPS):
        moved = actual[:, k] != 0
        silent = not np.any(pred[:, k])
        out[f"r2_rw_t{k + 1}"] = float(r2[k])
        out[f"mae_t{k + 1}"] = float(np.mean(np.abs(pred[:, k] - actual[:, k])))
        out[f"dir_acc_t{k + 1}"] = (
            np.nan
            if silent
            else float(np.mean(np.sign(pred[moved, k]) == np.sign(actual[moved, k])))
        )
        out[f"dm_p_t{k + 1}"] = (
            np.nan
            if silent
            else diebold_mariano(
                ((pred[:, k] - actual[:, k]) ** 2)[order], (actual[:, k] ** 2)[order], k
            )
        )
    return out


def evaluate(arch: str, p: dict[str, Any], data: Data, seeds: tuple[int, ...]) -> dict:
    preds_val, preds_test, epochs, seconds = [], [], [], []
    for seed in seeds:
        began = time.perf_counter()
        net, _, epoch = fit(arch, p, data, seed)
        preds_val.append(predict(net, data, eval_rows(data, "val", p), p))
        preds_test.append(predict(net, data, eval_rows(data, "test", p), p))
        epochs.append(epoch)
        seconds.append(time.perf_counter() - began)
        del net
    val = metrics(np.mean(preds_val, axis=0), eval_rows(data, "val", p), data)
    test = metrics(np.mean(preds_test, axis=0), eval_rows(data, "test", p), data)
    seed_test = [r2_rw(pr, data.target[eval_rows(data, "test", p)]).mean() for pr in preds_test]
    return {
        "val_r2_rw": val["r2_rw_mean"],
        **{f"test_{k}": v for k, v in test.items()},
        "test_r2_rw_seed_std": float(np.std(seed_test)) if len(seeds) > 1 else np.nan,
        "epochs": float(np.mean(epochs)),
        "fit_seconds": float(np.mean(seconds)),
        "params": int(sum(x.numel() for x in build(arch, p).parameters())),
        "_test_pred": np.mean(preds_test, axis=0),
    }


# ---------------------------------------------------------------- stages


def stage_baselines(data: Data) -> pd.DataFrame:
    from sklearn.linear_model import Ridge

    rows_out = []
    test, val, train = data.rows["test"], data.rows["val"], data.rows["train"]
    zero = {"val": np.zeros((len(val), STEPS)), "test": np.zeros((len(test), STEPS))}
    drift = data.target[train].mean(axis=0)
    baselines = {
        "random_walk": zero,
        "train_drift": {
            "val": np.tile(drift, (len(val), 1)),
            "test": np.tile(drift, (len(test), 1)),
        },
    }
    p = {**DEFAULT, "window": 48, "inputs": "vol"}

    def flat(r: np.ndarray) -> np.ndarray:
        x = batch_x(data, torch.from_numpy(r).to(DEVICE), p["window"], p["inputs"])
        return x.reshape(len(r), -1).cpu().numpy()

    best = None
    for alpha in (1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7):
        model = Ridge(alpha=alpha).fit(flat(train), data.target[train])
        score = r2_rw(model.predict(flat(val)), data.target[val]).mean()
        if best is None or score > best[0]:
            best = (score, model)
    assert best is not None
    baselines["ridge"] = {"val": best[1].predict(flat(val)), "test": best[1].predict(flat(test))}
    for name, pr in baselines.items():
        rows_out.append(
            {
                "model": name,
                "val_r2_rw": r2_rw(pr["val"], data.target[val]).mean(),
                **{f"test_{k}": v for k, v in metrics(pr["test"], test, data).items()},
            }
        )
    return pd.DataFrame(rows_out)


def suggest(trial: Any, arch: str) -> dict[str, Any]:
    p = dict(DEFAULT)
    p.update(
        window=trial.suggest_categorical("window", WINDOWS),
        inputs=trial.suggest_categorical("inputs", INPUTS),
        loss=trial.suggest_categorical("loss", ["mse", "huber"]),
        lr=trial.suggest_float("lr", 1e-4, 3e-3, log=True),
        weight_decay=trial.suggest_float("weight_decay", 1e-6, 1e-2, log=True),
        dropout=trial.suggest_float("dropout", 0.0, 0.4),
        batch=trial.suggest_categorical("batch", [256, 512, 1024]),
        hidden=trial.suggest_categorical("hidden", [32, 64, 128, 256]),
    )
    if arch == "tcn":
        p["layers"] = trial.suggest_int("layers", 2, 6)
    else:
        p["layers"] = trial.suggest_int("layers", 1, 3)
    if arch == "patchtst":
        p["patch"] = trial.suggest_categorical("patch", [4, 8])
        p["heads"] = trial.suggest_categorical("heads", [2, 4])
    return p


def stage_tune(data: Data) -> pd.DataFrame:
    import optuna

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    rows = []
    for arch in ARCHS:

        def objective(trial: Any, arch: str = arch) -> float:
            p = suggest(trial, arch)
            began = time.perf_counter()
            _, score, epoch = fit(arch, p, data, seed=0)
            trial.set_user_attr("seconds", time.perf_counter() - began)
            trial.set_user_attr("epoch", epoch)
            log(
                f"{arch} t{trial.number:02d} val_r2={score:+.5f} epoch={epoch} "
                f"{time.perf_counter() - began:.0f}s {trial.params}"
            )
            return score

        study = optuna.create_study(
            direction="maximize", sampler=optuna.samplers.TPESampler(seed=0, n_startup_trials=6)
        )
        study.optimize(objective, n_trials=TRIALS)
        for t in study.trials:
            rows.append(
                {
                    "arch": arch,
                    "trial": t.number,
                    "val_r2_rw": t.value,
                    "seconds": t.user_attrs["seconds"],
                    "epoch": t.user_attrs["epoch"],
                    **t.params,
                }
            )
    return pd.DataFrame(rows)


def best_params(trials: pd.DataFrame, arch: str) -> dict[str, Any]:
    row = trials[trials["arch"] == arch].sort_values("val_r2_rw", ascending=False).iloc[0]
    p = dict(DEFAULT)
    for key in (
        "window",
        "inputs",
        "loss",
        "lr",
        "weight_decay",
        "dropout",
        "batch",
        "hidden",
        "layers",
        "patch",
        "heads",
    ):
        if key in row and pd.notna(row[key]):
            value = row[key]
            p[key] = (
                value
                if isinstance(value, str)
                else (
                    int(value)
                    if float(value).is_integer() and key not in ("lr", "weight_decay", "dropout")
                    else float(value)
                )
            )
    return p


def bootstrap_ci(data: Data, draws: int = 2000, block_hours: int = 168) -> pd.DataFrame:
    """Weekly block bootstrap of the pooled test R² vs random walk for each tuned model."""
    rows = data.rows["test"]
    actual = data.target[rows]
    t = rows % data.t_count
    starts = np.unique(t)[::block_hours]
    block = np.searchsorted(starts, t, side="right") - 1
    rng = np.random.default_rng(0)
    picks = rng.integers(0, len(starts), (draws, len(starts)))
    out = []
    for arch in ARCHS:
        path = OUT / f"test_pred_{arch}.npy"
        if not path.exists():
            continue
        pred = np.load(path)
        err = np.bincount(block, ((pred - actual) ** 2).sum(axis=1), len(starts))
        base = np.bincount(block, (actual**2).sum(axis=1), len(starts))
        samples = 1 - err[picks].sum(axis=1) / base[picks].sum(axis=1)
        out.append(
            {
                "arch": arch,
                "r2_rw_pooled": 1 - err.sum() / base.sum(),
                "se": samples.std(),
                "ci_low": np.percentile(samples, 2.5),
                "ci_high": np.percentile(samples, 97.5),
            }
        )
    return pd.DataFrame(out)


def stage_magnitude(data: Data, arch: str, p: dict[str, Any]) -> list[dict[str, Any]]:
    """Same network and inputs, but the target is the size of the move, not its sign.

    R² is measured against the training mean of the target, i.e. against the EWMA
    volatility forecast that is already built into the normalisation.
    """
    signed = data.target
    data.target = np.abs(signed)
    try:
        train, test = data.rows["train"], data.rows["test"]
        mean = data.target[train].mean(axis=0)
        actual = data.target[test]

        def r2(pred: np.ndarray) -> np.ndarray:
            return 1 - ((pred - actual) ** 2).sum(axis=0) / ((actual - mean) ** 2).sum(axis=0)

        out = []
        for seed in SEEDS:
            net, _, epoch = fit(arch, p, data, seed)
            scores = r2(predict(net, data, test, p))
            out.append(
                {
                    "seed": seed,
                    "epoch": epoch,
                    **{f"r2_t{k + 1}": float(s) for k, s in enumerate(scores)},
                }
            )
            log(f"magnitude seed {seed}: R² {np.round(scores, 4)}")
        return out
    finally:
        data.target = signed


def run(stage: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    data = load()
    test_from = data.index[data.rows["test"][0] % data.t_count]
    log(
        f"device={DEVICE} rows train={len(data.rows['train'])} val={len(data.rows['val'])} "
        f"test={len(data.rows['test'])}; test from {test_from}"
    )
    stages = ("baselines", "first", "tune", "tuned", "data", "scaling", "magnitude")
    todo = stages if stage == "all" else (stage,)

    if "baselines" in todo and not (OUT / "baselines.csv").exists():
        stage_baselines(data).to_csv(OUT / "baselines.csv", index=False)
        log("baselines done")

    if "first" in todo and not (OUT / "first_models.csv").exists():
        out = []
        for arch in ARCHS:
            res = evaluate(arch, DEFAULT, data, (0,))
            res.pop("_test_pred")
            out.append({"arch": arch, **res})
            log(f"first {arch}: val {res['val_r2_rw']:+.5f} test {res['test_r2_rw_mean']:+.5f}")
        pd.DataFrame(out).to_csv(OUT / "first_models.csv", index=False)

    if "tune" in todo and not (OUT / "tuning_trials.csv").exists():
        stage_tune(data).to_csv(OUT / "tuning_trials.csv", index=False)

    trials = (
        pd.read_csv(OUT / "tuning_trials.csv") if (OUT / "tuning_trials.csv").exists() else None
    )
    if "tuned" in todo and not (OUT / "tuned_models.csv").exists():
        assert trials is not None
        out, configs = [], {}
        for arch in ARCHS:
            p = best_params(trials, arch)
            configs[arch] = p
            res = evaluate(arch, p, data, SEEDS)
            pred = res.pop("_test_pred")
            np.save(OUT / f"test_pred_{arch}.npy", pred)
            out.append({"arch": arch, **res})
            log(f"tuned {arch}: val {res['val_r2_rw']:+.5f} test {res['test_r2_rw_mean']:+.5f}")
        pd.DataFrame(out).to_csv(OUT / "tuned_models.csv", index=False)
        (OUT / "tuned_configs.json").write_text(json.dumps(configs, indent=1), encoding="utf-8")

    if (OUT / "tuned_models.csv").exists():
        tuned = pd.read_csv(OUT / "tuned_models.csv")
        best_arch = str(tuned.sort_values("val_r2_rw", ascending=False).iloc[0]["arch"])
        configs = json.loads((OUT / "tuned_configs.json").read_text(encoding="utf-8"))
        base = configs[best_arch]
    else:
        best_arch, base = "", {}

    if "data" in todo and not (OUT / "data_experiments.csv").exists() and best_arch:
        variants: list[tuple[str, str, dict[str, Any]]] = []
        for v in INPUTS:
            variants.append(("inputs", v, {"inputs": v}))
        for v in ("vol", "raw"):
            variants.append(("target", v, {"target": v}))
        for v in ("mse", "huber"):
            variants.append(("loss", v, {"loss": v}))
        for v in WINDOWS:
            variants.append(("window", str(v), {"window": v}))
        variants.append(("assets", "all four (scored on BTC)", {"assets_eval": "BTC"}))
        variants.append(("assets", "BTC only", {"assets": "BTC"}))
        out = []
        for factor, value, change in variants:
            p = {**base, **{k: v for k, v in change.items() if k != "assets_eval"}}
            res = evaluate(best_arch, p, data, SEEDS)
            pred = res.pop("_test_pred")
            if "assets_eval" in change:
                rows = data.rows["test"]
                keep = rows // data.t_count == 0
                res.update(
                    {f"test_{k}": v for k, v in metrics(pred[keep], rows[keep], data).items()}
                )
            out.append({"factor": factor, "value": value, "arch": best_arch, **res})
            log(
                f"data {factor}={value}: val {res['val_r2_rw']:+.5f} "
                f"test {res['test_r2_rw_mean']:+.5f}"
            )
        pd.DataFrame(out).to_csv(OUT / "data_experiments.csv", index=False)

    if "scaling" in todo and not (OUT / "scaling.csv").exists() and best_arch:
        out = []
        for fraction in (0.125, 0.25, 0.5, 1.0):
            res = evaluate(best_arch, {**base, "train_fraction": fraction}, data, SEEDS)
            res.pop("_test_pred")
            out.append({"axis": "data", "value": fraction, **res})
            log(f"scaling data {fraction}: test {res['test_r2_rw_mean']:+.5f}")
        for mult in (0.25, 0.5, 1.0, 2.0, 4.0):
            hidden = max(8, int(base["hidden"] * mult))
            if best_arch == "patchtst":
                hidden = max(base["heads"] * 4, hidden - hidden % base["heads"])
            res = evaluate(best_arch, {**base, "hidden": hidden}, data, SEEDS)
            res.pop("_test_pred")
            out.append({"axis": "width", "value": hidden, **res})
            log(f"scaling width {hidden}: test {res['test_r2_rw_mean']:+.5f}")
        pd.DataFrame(out).to_csv(OUT / "scaling.csv", index=False)

    if "magnitude" in todo and not (OUT / "magnitude.csv").exists() and best_arch:
        pd.DataFrame(stage_magnitude(data, best_arch, base)).to_csv(
            OUT / "magnitude.csv", index=False
        )

    if best_arch and (OUT / f"test_pred_{best_arch}.npy").exists():
        pred = np.load(OUT / f"test_pred_{best_arch}.npy")
        rows = data.rows["test"]
        per_asset = []
        for a, asset in enumerate(ASSETS):
            keep = rows // data.t_count == a
            per_asset.append({"asset": asset, **metrics(pred[keep], rows[keep], data)})
        pd.DataFrame(per_asset).to_csv(OUT / "best_by_asset.csv", index=False)
        bootstrap_ci(data).to_csv(OUT / "bootstrap_ci.csv", index=False)
        (OUT / "summary.json").write_text(
            json.dumps(
                {
                    "best_arch": best_arch,
                    "config": base,
                    "test_from": str(data.index[rows[0] % data.t_count]),
                },
                indent=1,
            ),
            encoding="utf-8",
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--stage",
        default="all",
        choices=["all", "baselines", "first", "tune", "tuned", "data", "scaling", "magnitude"],
    )
    run(parser.parse_args().stage)


if __name__ == "__main__":
    main()

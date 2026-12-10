"""Tune PatchTST on its own, then retrain and score train, validation and test.

The shared search in ``next3_dl.py`` only moved the patch length and the number of heads.
This search adds the choices from the PatchTST paper:

- channel-independent encoding (each input channel goes through a shared transformer);
- overlapping patches (stride of half a patch, or a full patch);
- RevIN on the input window;
- feed-forward width and the head (mean of tokens, or all tokens flattened);
- GELU or ReLU, windows up to 336 hours.

The first trial is the configuration that won the shared search, so a new setting replaces
it only when the validation score is higher. The test year is not used until the winner
is retrained with three seeds.

Usage:
    python scripts/patchtst_tune.py
    python scripts/patchtst_tune.py --stage train
"""

from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path
from typing import Any

import next3_dl as base
import numpy as np
import pandas as pd
import torch
from torch import nn

TRIALS = 48
MAX_EPOCHS = base.MAX_EPOCHS
STEPS_PER_EPOCH = base.STEPS_PER_EPOCH
PATIENCE = base.PATIENCE
SEEDS = base.SEEDS
OUT = Path("reports/patchtst")
PROBE = 16384

# Winner of the shared 30-trial search. RevIN off, channels mixed, no overlap:
# that is the old PatchTST, apart from the activation, which is searched too.
PREVIOUS = {
    "window": 168,
    "patch": 8,
    "stride": 8,
    "stride_mode": "equal",
    "inputs": "cross",
    "revin": 0,
    "channel_independent": 0,
    "layers": 1,
    "hidden": 256,
    "heads": 2,
    "ff_mult": 2,
    "head": "mean",
    "activation": "relu",
    "dropout": 0.0002522037384518,
    "lr": 0.0023297381706092,
    "weight_decay": 0.0001872814688319,
    "batch": 1024,
    "loss": "mse",
    "target": "vol",
    "train_fraction": 1.0,
    "assets": "all",
}


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


class PatchTSTEx(nn.Module):
    """PatchTST with the paper's channel-independent option, RevIN and two heads."""

    def __init__(self, p: dict[str, Any], n_channels: int) -> None:
        super().__init__()
        d = int(p["hidden"])
        self.patch = int(p["patch"])
        self.stride = int(p["stride"])
        self.n_tokens = (int(p["window"]) - self.patch) // self.stride + 1
        self.ci = bool(int(p["channel_independent"]))
        self.do_revin = bool(int(p["revin"]))
        self.pool = str(p["head"])
        if self.n_tokens < 2:
            raise ValueError(f"window {p['window']} is too short for patch {self.patch}")
        if self.do_revin:
            self.revin_w = nn.Parameter(torch.ones(n_channels))
            self.revin_b = nn.Parameter(torch.zeros(n_channels))
        in_dim = self.patch if self.ci else self.patch * n_channels
        self.embed = nn.Linear(in_dim, d)
        self.pos = nn.Parameter(torch.randn(1, self.n_tokens, d) * 0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=d,
            nhead=int(p["heads"]),
            dim_feedforward=int(p["ff_mult"]) * d,
            dropout=float(p["dropout"]),
            batch_first=True,
            norm_first=True,
            activation=str(p["activation"]),
        )
        depth = int(p["layers"])
        self.encoder = nn.TransformerEncoder(layer, depth, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)
        width = n_channels if self.ci else 1
        head_in = width * d if self.pool == "mean" else width * self.n_tokens * d
        self.head = nn.Linear(head_in, base.STEPS)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.do_revin:
            mean = x.mean(dim=1, keepdim=True)
            var = x.var(dim=1, keepdim=True, unbiased=False)
            x = (x - mean) / torch.sqrt(var + 1e-5) * self.revin_w + self.revin_b
        length = self.stride * (self.n_tokens - 1) + self.patch
        patches = x[:, -length:].transpose(1, 2).unfold(2, self.patch, self.stride)
        batch, channels, n_tokens, _patch = patches.shape
        if self.ci:
            tokens = patches.reshape(batch * channels, n_tokens, self.patch)
            hidden = self.norm(self.encoder(self.embed(tokens) + self.pos))
            if self.pool == "mean":
                flat = hidden.mean(dim=1).reshape(batch, channels * hidden.shape[-1])
            else:
                flat = hidden.reshape(batch, -1)
        else:
            tokens = patches.permute(0, 2, 1, 3).reshape(batch, n_tokens, -1)
            hidden = self.norm(self.encoder(self.embed(tokens) + self.pos))
            flat = hidden.mean(dim=1) if self.pool == "mean" else hidden.reshape(batch, -1)
        return self.head(flat)


def n_tokens_of(window: int, patch: int, stride: int) -> int:
    return (window - patch) // stride + 1


def suggest(trial: Any) -> dict[str, Any]:
    """Draw one configuration.

    A patch of 4 hours on a 336-hour window made about 80 tokens and took 20 minutes
    per trial on this GPU, for the same validation score as a small model. Tokens are
    capped at 42, and the batch is cut when channel-independent encoding would multiply
    the sequence cost.
    """
    p = dict(PREVIOUS)
    window = int(trial.suggest_categorical("window", [48, 96, 168, 336]))
    patch = int(trial.suggest_categorical("patch", [8, 12, 16, 24]))
    stride_mode = str(trial.suggest_categorical("stride_mode", ["equal", "half"]))
    stride = patch if stride_mode == "equal" else max(patch // 2, 1)
    if n_tokens_of(window, patch, stride) > 42:
        stride = patch
        stride_mode = "equal"
    p.update(
        window=window,
        patch=patch,
        stride=stride,
        stride_mode=stride_mode,
        inputs=str(trial.suggest_categorical("inputs", ["own", "vol", "cross"])),
        revin=int(trial.suggest_categorical("revin", [0, 1])),
        channel_independent=int(trial.suggest_categorical("channel_independent", [0, 1])),
        layers=int(trial.suggest_int("layers", 1, 3)),
        hidden=int(trial.suggest_categorical("hidden", [64, 128, 256])),
        heads=int(trial.suggest_categorical("heads", [2, 4, 8])),
        ff_mult=int(trial.suggest_categorical("ff_mult", [1, 2, 4])),
        head=str(trial.suggest_categorical("head", ["mean", "flatten"])),
        activation=str(trial.suggest_categorical("activation", ["relu", "gelu"])),
        dropout=float(trial.suggest_float("dropout", 0.0, 0.3)),
        lr=float(trial.suggest_float("lr", 1e-4, 3e-3, log=True)),
        weight_decay=float(trial.suggest_float("weight_decay", 1e-6, 1e-2, log=True)),
        batch=int(trial.suggest_categorical("batch", [256, 512, 1024])),
        loss=str(trial.suggest_categorical("loss", ["mse", "huber"])),
    )
    if p["hidden"] % p["heads"] != 0:
        p["heads"] = 4
    channels = base.channels(p["inputs"]) if p["channel_independent"] else 1
    tokens = n_tokens_of(p["window"], p["patch"], p["stride"])
    while p["batch"] > 128 and tokens**2 * p["batch"] * channels * p["layers"] > 1_200_000:
        p["batch"] //= 2
    return p


def fit(
    data: base.Data,
    p: dict[str, Any],
    seed: int,
    max_epochs: int = MAX_EPOCHS,
    steps: int = STEPS_PER_EPOCH,
) -> tuple[nn.Module, float, int, list[dict[str, float]]]:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    train = base.select_train(data, p)
    val = base.eval_rows(data, "val", p)
    y_train = torch.from_numpy(data.target[train].astype(np.float32)).to(base.DEVICE)
    train_t = torch.from_numpy(train).to(base.DEVICE)
    probe = train[rng.choice(len(train), size=min(PROBE, len(train)), replace=False)]
    net = PatchTSTEx(p, base.channels(p["inputs"])).to(base.DEVICE)
    optim = torch.optim.AdamW(net.parameters(), lr=p["lr"], weight_decay=p["weight_decay"])
    loss_fn: nn.Module = nn.MSELoss() if p["loss"] == "mse" else nn.HuberLoss(delta=1.0)
    best, best_state, best_epoch, bad = -np.inf, None, 0, 0
    history: list[dict[str, float]] = []
    for epoch in range(1, max_epochs + 1):
        net.train()
        losses: list[float] = []
        started = time.perf_counter()
        for _ in range(steps):
            idx = torch.from_numpy(rng.integers(0, len(train), p["batch"])).to(base.DEVICE)
            amp = torch.autocast(
                base.DEVICE.type, dtype=torch.bfloat16, enabled=base.DEVICE.type == "cuda"
            )
            with amp:
                pred = net(base.batch_x(data, train_t[idx], p["window"], p["inputs"])).float()
            loss = loss_fn(pred, y_train[idx])
            optim.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            optim.step()
            losses.append(loss.detach())
        val_r2 = float(base.r2_rw(base.predict(net, data, val, p), data.target[val]).mean())
        train_r2 = float(base.r2_rw(base.predict(net, data, probe, p), data.target[probe]).mean())
        history.append(
            {
                "seed": seed,
                "epoch": epoch,
                "train_r2": train_r2,
                "val_r2": val_r2,
                "train_loss": float(torch.stack(losses).mean()),
                "seconds": time.perf_counter() - started,
            }
        )
        if val_r2 > best + 1e-6:
            best = val_r2
            best_state = copy.deepcopy(net.state_dict())
            best_epoch = epoch
            bad = 0
        else:
            bad += 1
            if bad >= PATIENCE:
                break
    assert best_state is not None
    net.load_state_dict(best_state)
    return net, float(best), best_epoch, history


def self_check(data: base.Data) -> None:
    rows = torch.from_numpy(data.rows["val"][:16]).to(base.DEVICE)
    specs = [
        PREVIOUS,
        {**PREVIOUS, "revin": 1, "channel_independent": 1, "stride": 4, "head": "flatten"},
    ]
    for p in specs:
        net = PatchTSTEx(p, base.channels(p["inputs"])).to(base.DEVICE)
        out = net(base.batch_x(data, rows, p["window"], p["inputs"]))
        if out.shape != (16, base.STEPS):
            raise RuntimeError(f"bad shape {tuple(out.shape)} for {p['head']}")
    log("self check ok")


def tune(data: base.Data) -> pd.DataFrame:
    import optuna

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "trials.csv"
    rows: list[dict[str, Any]] = []
    if path.exists():
        rows = pd.read_csv(path).to_dict("records")
        log(f"resume tuning from {len(rows)} finished trials")

    def objective(trial: Any) -> float:
        p = suggest(trial)
        started = time.perf_counter()
        try:
            net, score, epoch, _hist = fit(data, p, seed=0)
            n_params = int(sum(x.numel() for x in net.parameters()))
            del net
        except RuntimeError as exc:
            if "out of memory" not in str(exc).lower():
                raise
            torch.cuda.empty_cache()
            score, epoch, n_params = -1.0, 0, 0
            log(f"trial {len(rows)}: out of memory, skipped")
        row = {
            "trial": len(rows),
            "val_r2_rw": score,
            "epoch": epoch,
            "seconds": time.perf_counter() - started,
            "n_params": n_params,
            **p,
        }
        rows.append(row)
        pd.DataFrame(rows).to_csv(path, index=False)
        log(
            f"trial {row['trial']:02d} val_r2={score:+.5f} epoch={epoch} "
            f"{row['seconds']:.0f}s params={n_params} "
            f"win={p['window']} patch={p['patch']} stride={p['stride']} {p['inputs']} "
            f"ci={p['channel_independent']} revin={p['revin']} head={p['head']} "
            f"d={p['hidden']} L={p['layers']} act={p['activation']}"
        )
        return float(score)

    remaining = TRIALS - len(rows)
    if remaining <= 0:
        return pd.DataFrame(rows)
    sampler = optuna.samplers.TPESampler(seed=0, n_startup_trials=12)
    study = optuna.create_study(direction="maximize", sampler=sampler)
    if not rows:
        study.enqueue_trial(
            {
                "window": PREVIOUS["window"],
                "patch": PREVIOUS["patch"],
                "stride_mode": PREVIOUS["stride_mode"],
                "inputs": PREVIOUS["inputs"],
                "revin": PREVIOUS["revin"],
                "channel_independent": PREVIOUS["channel_independent"],
                "layers": PREVIOUS["layers"],
                "hidden": PREVIOUS["hidden"],
                "heads": PREVIOUS["heads"],
                "ff_mult": PREVIOUS["ff_mult"],
                "head": PREVIOUS["head"],
                "activation": PREVIOUS["activation"],
                "dropout": PREVIOUS["dropout"],
                "lr": PREVIOUS["lr"],
                "weight_decay": PREVIOUS["weight_decay"],
                "batch": PREVIOUS["batch"],
                "loss": PREVIOUS["loss"],
            }
        )
    study.optimize(objective, n_trials=remaining)
    return pd.DataFrame(rows)


def best_config(trials: pd.DataFrame) -> dict[str, Any]:
    row = trials.sort_values("val_r2_rw", ascending=False).iloc[0]
    p = dict(PREVIOUS)
    ints = (
        "window",
        "patch",
        "stride",
        "revin",
        "channel_independent",
        "layers",
        "hidden",
        "heads",
        "ff_mult",
        "batch",
    )
    floats = ("dropout", "lr", "weight_decay")
    strings = ("stride_mode", "inputs", "head", "activation", "loss")
    for key in ints:
        p[key] = int(row[key])
    for key in floats:
        p[key] = float(row[key])
    for key in strings:
        p[key] = str(row[key])
    return p


def metric_row(split: str, seed: str, pred: np.ndarray, rows: np.ndarray, data: base.Data) -> dict:
    scored = base.metrics(pred, rows, data)
    return {"split": split, "seed": seed, **scored}


def train_final(data: base.Data, p: dict[str, Any]) -> None:
    histories: list[dict[str, float]] = []
    collected: dict[str, list[np.ndarray]] = {"train": [], "val": [], "test": []}
    split_rows = {
        "train": base.select_train(data, p),
        "val": base.eval_rows(data, "val", p),
        "test": base.eval_rows(data, "test", p),
    }
    table: list[dict[str, Any]] = []
    for seed in SEEDS:
        started = time.perf_counter()
        net, _score, epoch, history = fit(data, p, seed)
        histories.extend(history)
        for split, rows in split_rows.items():
            pred = base.predict(net, data, rows, p)
            collected[split].append(pred)
            table.append(metric_row(split, str(seed), pred, rows, data))
        log(
            f"seed {seed} best epoch {epoch} in {time.perf_counter() - started:.0f}s "
            f"test {table[-1]['r2_rw_mean']:+.5f}"
        )
        del net
        torch.cuda.empty_cache()
    for split, rows in split_rows.items():
        mean = np.mean(collected[split], axis=0)
        table.append(metric_row(split, "mean", mean, rows, data))
    pd.DataFrame(table).to_csv(OUT / "metrics.csv", index=False)
    pd.DataFrame(histories).to_csv(OUT / "history.csv", index=False)
    write_test_frame(data, split_rows["test"], np.mean(collected["test"], axis=0))
    write_bootstrap(data, split_rows["test"], np.mean(collected["test"], axis=0))


def write_test_frame(data: base.Data, rows: np.ndarray, pred: np.ndarray) -> None:
    closes = pd.DataFrame(
        {a: pd.read_parquet(f"data/raw/{a}-USDT/1h.parquet")["close"] for a in base.ASSETS}
    ).dropna()
    closes.index = pd.to_datetime(closes.index, utc=True)
    if len(closes) != data.t_count:
        raise RuntimeError("close panel does not match the training panel")
    asset = rows // data.t_count
    t = rows % data.t_count
    actual = data.target[rows]
    z = data.z.detach().float().cpu().numpy()
    frame = pd.DataFrame(
        {
            "asset": [base.ASSETS[int(i)] for i in asset],
            "time": data.index[t],
            "close": closes.to_numpy()[t, asset],
            "vol": data.vol[rows],
            "z_last": z[t, asset],
            "y1": actual[:, 0],
            "y2": actual[:, 1],
            "y3": actual[:, 2],
            "p1": pred[:, 0],
            "p2": pred[:, 1],
            "p3": pred[:, 2],
        }
    )
    frame.to_parquet(OUT / "test_frame.parquet", index=False)
    log(f"test frame {len(frame)} rows")


def write_bootstrap(data: base.Data, rows: np.ndarray, pred: np.ndarray, draws: int = 2000) -> None:
    """Weekly block bootstrap of the pooled test R². Same block length as next3_dl."""
    actual = data.target[rows]
    t = rows % data.t_count
    starts = np.unique(t)[::168]
    block = np.searchsorted(starts, t, side="right") - 1
    err = np.bincount(block, ((pred - actual) ** 2).sum(axis=1), len(starts))
    base_err = np.bincount(block, (actual**2).sum(axis=1), len(starts))
    rng = np.random.default_rng(0)
    picks = rng.integers(0, len(starts), (draws, len(starts)))
    samples = 1 - err[picks].sum(axis=1) / base_err[picks].sum(axis=1)
    ci = {
        "r2_rw_pooled": float(1 - err.sum() / base_err.sum()),
        "se": float(samples.std()),
        "ci_low": float(np.percentile(samples, 2.5)),
        "ci_high": float(np.percentile(samples, 97.5)),
        "draws": draws,
        "block_hours": 168,
    }
    (OUT / "bootstrap.json").write_text(json.dumps(ci, indent=1), encoding="utf-8")


def run(stage: str) -> None:
    torch.set_float32_matmul_precision("high")
    OUT.mkdir(parents=True, exist_ok=True)
    data = base.load()
    self_check(data)
    log(
        f"device={base.DEVICE} train={len(data.rows['train'])} "
        f"val={len(data.rows['val'])} test={len(data.rows['test'])}"
    )
    if stage in ("all", "tune"):
        trials = tune(data)
        p = best_config(trials)
        (OUT / "config.json").write_text(
            json.dumps(
                {"selected_on": "val", "test_used_for_selection": False, "config": p}, indent=1
            ),
            encoding="utf-8",
        )
        best = trials["val_r2_rw"].max()
        log(f"tuning done, best val R² {best:+.5f}")
    if stage in ("all", "train"):
        saved = json.loads((OUT / "config.json").read_text(encoding="utf-8"))
        train_final(data, saved["config"])
        log("train and test done")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", default="all", choices=["all", "tune", "train"])
    run(parser.parse_args().stage)


if __name__ == "__main__":
    main()

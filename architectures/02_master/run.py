"""Train MASTER on the residual to S&P 500 and score the pair trade."""

from __future__ import annotations

import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1] / "01_itransformer_decision"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import Config  # noqa: E402
from model import MasterResidual  # noqa: E402

from data import iter_samples, load_panel, split_bounds  # noqa: E402

WINDOW = 512
RUN_DIR = Path(__file__).resolve().parent / "runs"
NY = "America/New_York"


def main() -> None:
    cfg = replace(Config(), window=WINDOW, batch=256, epochs=6, patience=2)
    print("loading bid and ask", flush=True)
    frame = load_panel(cfg)
    samples = iter_samples(frame, cfg, cfg.eval_stride)
    market = market_features(samples.index)
    market[:, 3] = np.sign(samples.x[:, 0, -60:].sum(axis=1))
    val_start, test_start = split_bounds(samples.index, cfg)
    residual = samples.next_ret.copy()
    residual[:, 1:] = samples.next_ret[:, 1:] - samples.next_ret[:, :1]
    residual[:, 0] = 0.0
    print(f"samples {len(samples.index)}", flush=True)
    report = {
        "residual": fit_and_walk(samples, market, residual, cfg, val_start, test_start, True),
        "raw": fit_and_walk(samples, market, samples.next_ret, cfg, val_start, test_start, False),
    }
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    (RUN_DIR / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


def market_features(index) -> np.ndarray:
    local = index.tz_convert(NY)
    hour = np.asarray(local.hour) + np.asarray(local.minute) / 60.0
    minute = np.asarray(local.hour) * 60 + np.asarray(local.minute)
    to_halt = np.clip((16 * 60 + 15 - minute) / (24 * 60), -1.0, 1.0)
    return np.column_stack(
        [
            np.sin(2 * np.pi * hour / 24),
            np.cos(2 * np.pi * hour / 24),
            to_halt,
            np.zeros(len(index)),
        ]
    ).astype(np.float32)


def fit_and_walk(samples, market, target, cfg, val_start, test_start, residual: bool) -> dict:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(cfg.seed)
    model = MasterResidual(WINDOW).to(device)
    train = np.flatnonzero(samples.label_time < val_start)
    val = np.flatnonzero((samples.index >= val_start) & (samples.label_time < test_start))
    _fit(model, samples, market, target, train, val, cfg, device)
    past = np.flatnonzero(samples.label_time < test_start)
    _train_epochs(model, samples, market, target, past, cfg, device, 1)
    test_end = samples.index[-1]
    span = test_end - test_start
    steps = 20
    pooled = []
    for step in range(steps):
        left = test_start + span * (step / steps)
        right = test_start + span * ((step + 1) / steps)
        rows = np.flatnonzero((samples.index >= left) & (samples.index < right))
        pooled.append(_trade(model, samples, market, rows, device, residual))
        if step + 1 == steps:
            break
        learned = np.flatnonzero(samples.label_time < right)
        _train_epochs(model, samples, market, target, learned, cfg, device, 1, lr=cfg.lr * 0.1)
    bp = np.concatenate(pooled) * 1e4
    traded = bp[bp != 0]
    if len(traded) < 2:
        return {"n": int(len(traded)), "mean_bp": float("nan"), "se_bp": float("nan")}
    se = float(traded.std(ddof=1) / np.sqrt(len(traded)))
    mean = float(traded.mean())
    return {
        "n": int(len(traded)),
        "mean_bp": mean,
        "se_bp": se,
        "above_two_se": bool(mean > 2.0 * se),
        "share": float(len(traded) / max(len(bp), 1)),
    }


def _fit(model, samples, market, target, train, val, cfg, device) -> None:
    best = 1e9
    best_state = None
    wait = 0
    for epoch in range(cfg.epochs):
        _train_epochs(model, samples, market, target, train, cfg, device, 1)
        score = _mse(model, samples, market, target, val, cfg, device)
        print(f"epoch {epoch} val mse {score:.6e}", flush=True)
        if score < best:
            best = score
            wait = 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= cfg.patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)


def _train_epochs(model, samples, market, target, rows, cfg, device, epochs, lr=None) -> None:
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr if lr is None else lr)
    loss_fn = nn.MSELoss()
    model.train()
    order = np.array(rows, copy=True)
    for _ in range(epochs):
        np.random.default_rng(cfg.seed).shuffle(order)
        for start in range(0, len(order), cfg.batch):
            batch = order[start : start + cfg.batch]
            x = torch.from_numpy(np.ascontiguousarray(samples.x[batch])).to(device)
            m = torch.from_numpy(np.ascontiguousarray(market[batch])).to(device)
            y = torch.from_numpy(np.ascontiguousarray(target[batch])).to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(x, m), y)
            loss.backward()
            optimizer.step()


@torch.no_grad()
def _mse(model, samples, market, target, rows, cfg, device) -> float:
    model.eval()
    total = 0.0
    count = 0
    for start in range(0, len(rows), cfg.batch):
        batch = rows[start : start + cfg.batch]
        x = torch.from_numpy(np.ascontiguousarray(samples.x[batch])).to(device)
        m = torch.from_numpy(np.ascontiguousarray(market[batch])).to(device)
        y = torch.from_numpy(np.ascontiguousarray(target[batch])).to(device)
        pred = model(x, m)
        total += float(((pred - y) ** 2).sum().cpu())
        count += int(y.numel())
    return total / max(count, 1)


@torch.no_grad()
def _trade(model, samples, market, rows, device, residual: bool) -> np.ndarray:
    model.eval()
    out = []
    for start in range(0, len(rows), 256):
        batch = rows[start : start + 256]
        x = torch.from_numpy(np.ascontiguousarray(samples.x[batch])).to(device)
        m = torch.from_numpy(np.ascontiguousarray(market[batch])).to(device)
        pred = model(x, m).cpu().numpy()
        nxt = samples.next_ret[batch]
        spr = samples.spread[batch]
        for i in range(len(batch)):
            out.append(_one(pred[i], nxt[i], spr[i], residual))
    return np.asarray(out, dtype=np.float64)


def _one(pred, nxt, spr, residual: bool) -> float:
    best = 0.0
    best_edge = 0.0
    assets = range(1, 4) if residual else range(4)
    for asset in assets:
        cost = float(spr[asset] + (spr[0] if residual else 0.0))
        edge = abs(float(pred[asset])) - cost
        if edge <= best_edge:
            continue
        side = 1.0 if pred[asset] > 0 else -1.0
        move = float(nxt[asset] - (nxt[0] if residual else 0.0))
        best = side * move - cost
        best_edge = edge
    return best


if __name__ == "__main__":
    main()

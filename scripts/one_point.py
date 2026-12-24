"""Is one PatchTST output better than three?

Same network and split as the tuned PatchTST. Three heads, one seed each:

- three cumulative returns, t+1, t+2 and t+3;
- only the next hour;
- only the three-hour return.

Early stopping uses R² against a random walk on the head's own target.
The test year is reported, not used to pick a head.

Usage (PYTHONPATH=scripts):
    python scripts/one_point.py
"""

from __future__ import annotations

import json
from pathlib import Path

import next3_dl as base
import numpy as np
import patchtst_tune as pt
import torch
from torch import nn

OUT = Path("reports/one_point")


def log(message: str) -> None:
    import time

    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def r2(pred: np.ndarray, actual: np.ndarray) -> float:
    return float(1 - np.sum((pred - actual) ** 2) / np.sum(actual**2))


def predict(net: nn.Module, data: base.Data, rows: np.ndarray, params: dict) -> np.ndarray:
    net.eval()
    pieces = []
    chunks = torch.from_numpy(rows).to(base.DEVICE).split(8192)
    amp = torch.autocast(base.DEVICE.type, dtype=torch.bfloat16, enabled=base.DEVICE.type == "cuda")
    with torch.no_grad(), amp:
        for chunk in chunks:
            x = base.batch_x(data, chunk, params["window"], params["inputs"])
            pieces.append(net(x).float().cpu().numpy())
    return np.concatenate(pieces)


def fit_columns(data: base.Data, params: dict, columns: tuple[int, ...]) -> nn.Module:
    train = base.select_train(data, params)
    val = base.eval_rows(data, "val", params)
    y_train = torch.from_numpy(data.target[train][:, columns].astype(np.float32)).to(base.DEVICE)
    if y_train.ndim == 1:
        y_train = y_train.unsqueeze(1)
    train_rows = torch.from_numpy(train).to(base.DEVICE)
    torch.manual_seed(0)
    net = pt.PatchTSTEx(params, base.channels(params["inputs"])).to(base.DEVICE)
    net.head = nn.Linear(net.head.in_features, len(columns)).to(base.DEVICE)
    optim = torch.optim.AdamW(
        net.parameters(), lr=params["lr"], weight_decay=params["weight_decay"]
    )
    best, best_state, bad = -np.inf, None, 0
    rng = np.random.default_rng(0)
    for epoch in range(1, pt.MAX_EPOCHS + 1):
        net.train()
        for _ in range(pt.STEPS_PER_EPOCH):
            pick = torch.from_numpy(rng.integers(0, len(train), params["batch"])).to(base.DEVICE)
            amp = torch.autocast(
                base.DEVICE.type, dtype=torch.bfloat16, enabled=base.DEVICE.type == "cuda"
            )
            with amp:
                pred = net(base.batch_x(data, train_rows[pick], params["window"], params["inputs"]))
                pred = pred.float()
            loss = nn.functional.mse_loss(pred, y_train[pick])
            optim.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            optim.step()
        pred_val = predict(net, data, val, params)
        actual = data.target[val][:, columns]
        if actual.ndim == 1:
            actual = actual[:, None]
        score = float(np.mean([r2(pred_val[:, i], actual[:, i]) for i in range(len(columns))]))
        log(f"cols {columns} epoch {epoch} val_r2 {score:+.5f}")
        if score > best + 1e-6:
            best, bad = score, 0
            best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
        else:
            bad += 1
            if bad >= pt.PATIENCE:
                break
    assert best_state is not None
    net.load_state_dict(best_state)
    return net


def evaluate(net: nn.Module, data: base.Data, params: dict, columns: tuple[int, ...]) -> dict:
    row: dict[str, float | str] = {"columns": ",".join(f"t+{c + 1}" for c in columns)}
    for split in ("val", "test"):
        rows = base.eval_rows(data, split, params)
        pred = predict(net, data, rows, params)
        actual = data.target[rows][:, columns]
        if actual.ndim == 1:
            actual = actual[:, None]
        scores = [r2(pred[:, i], actual[:, i]) for i in range(len(columns))]
        row[f"{split}_r2_mean"] = float(np.mean(scores))
        for column, score in zip(columns, scores, strict=True):
            row[f"{split}_r2_t{column + 1}"] = score
    return row


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    data = base.load()
    params = json.loads(Path("reports/patchtst/config.json").read_text(encoding="utf-8"))["config"]
    rows = []
    for columns in ((0, 1, 2), (0,), (2,)):
        net = fit_columns(data, params, columns)
        metrics = evaluate(net, data, params, columns)
        rows.append(metrics)
        log(str(metrics))
        del net
        torch.cuda.empty_cache()
    table = __import__("pandas").DataFrame(rows)
    table.to_csv(OUT / "compare.csv", index=False)
    print(table.round(5).to_string(index=False))


if __name__ == "__main__":
    main()

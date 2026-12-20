"""SMT versus the confirmed swing, then a take-or-pass network. Test is scored once."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent))

from barriers import simulate  # noqa: E402
from config import BATCH, EPOCHS, LR, PATIENCE, RUN_DIR, SEED, WINDOW  # noqa: E402
from events import find_events  # noqa: E402
from features import channel_cube, windows_at  # noqa: E402
from model import TakePass  # noqa: E402

from data import load_panel, split_bounds  # noqa: E402


def main() -> None:
    print("loading bid and ask", flush=True)
    panel = load_panel()
    index = panel["index"]
    print(f"open minutes {len(index)} from {index[0]} to {index[-1]}", flush=True)
    events = find_events(panel["high"], panel["low"])
    print(
        f"events {len(events['time'])} smt {int((events['kind'] == 1).sum())} "
        f"control {int((events['kind'] == 0).sum())}",
        flush=True,
    )
    smt = _book(events, panel, kind=1)
    control = _book(events, panel, kind=0)
    val_start, test_start = split_bounds(index)
    report = {
        "smt": _splits(smt, index, val_start, test_start),
        "control": _splits(control, index, val_start, test_start),
    }
    report["val_gap"] = _gap(report["smt"]["val"], report["control"]["val"])
    print(json.dumps(report["val_gap"], indent=2), flush=True)

    channels = channel_cube(panel["close"], panel["spread"], panel["volume"], index)
    net = _network(smt, channels, index, val_start, test_start)
    report["network"] = net
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    (RUN_DIR / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


def _book(events: dict[str, np.ndarray], panel: dict, kind: int) -> dict[str, np.ndarray]:
    keep = events["kind"] == kind
    subset = {key: value[keep] for key, value in events.items()}
    trades = simulate(
        subset,
        panel["high"],
        panel["low"],
        panel["close"],
        panel["spread"],
        panel["index"],
    )
    chosen = trades["event"]
    return {
        "time": subset["time"][chosen],
        "exit": trades["exit"],
        "net": trades["net"],
        "reason": trades["reason"],
    }


def _splits(book: dict[str, np.ndarray], index, val_start, test_start) -> dict:
    signal = index[book["time"]]
    done = index[book["exit"]]
    finite = np.isfinite(book["net"])
    masks = {
        "train": finite & (done < val_start),
        "val": finite & (signal >= val_start) & (done < test_start),
        "test": finite & (signal >= test_start),
    }
    return {name: _stats(book["net"][mask], book["reason"][mask]) for name, mask in masks.items()}


def _stats(net: np.ndarray, reason: np.ndarray) -> dict[str, float]:
    bp = net * 1e4
    if len(bp) < 2:
        return {"n": int(len(bp)), "mean_bp": float("nan"), "se_bp": float("nan")}
    return {
        "n": int(len(bp)),
        "mean_bp": float(bp.mean()),
        "se_bp": float(bp.std(ddof=1) / np.sqrt(len(bp))),
        "hit_stop": float(np.mean(reason == 0)),
        "hit_take": float(np.mean(reason == 1)),
        "hit_time": float(np.mean(reason == 2)),
    }


def _gap(smt: dict, control: dict) -> dict[str, float | bool]:
    diff = smt["mean_bp"] - control["mean_bp"]
    se = float(np.sqrt(smt["se_bp"] ** 2 + control["se_bp"] ** 2))
    return {
        "smt_minus_control_bp": float(diff),
        "se_bp": se,
        "smt_beats_control": bool(diff > 2.0 * se),
    }


def fit_take_pass(book, channels, index, val_start, test_start) -> dict:
    """Train the take-or-pass head. Returns validation and test probabilities."""
    from features import windows_at

    ok = (
        np.isfinite(book["net"])
        & (book["time"] >= WINDOW - 1)
        & np.isfinite(channels[book["time"]]).all(axis=1)
    )
    time = book["time"][ok]
    net = book["net"][ok]
    done = index[book["exit"][ok]]
    signal = index[time]
    x = windows_at(channels, time)
    finite_x = np.isfinite(x).all(axis=(1, 2))
    net = net[finite_x]
    done = done[finite_x]
    signal = signal[finite_x]
    x = x[finite_x]
    train = done < val_start
    val = (signal >= val_start) & (done < test_start)
    test = signal >= test_start
    if train.sum() < 50 or val.sum() < 20:
        return {"skipped": True, "train": int(train.sum()), "val": int(val.sum())}

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(SEED)
    model = TakePass(WINDOW).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=LR)
    y = (net > 0).astype(np.float32)
    pos = float(y[train].mean())
    weight = torch.tensor([(1.0 - pos) / max(pos, 1e-3)], device=device)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=weight)
    best = -1e9
    best_state = None
    wait = 0
    for epoch in range(EPOCHS):
        model.train()
        order = np.flatnonzero(train)
        np.random.default_rng(SEED + epoch).shuffle(order)
        for start in range(0, len(order), BATCH):
            rows = order[start : start + BATCH]
            xb = torch.from_numpy(x[rows]).to(device)
            yb = torch.from_numpy(y[rows]).to(device)
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()
        proba = _proba(model, x[val], device)
        score = _taken_from_proba(proba, net[val], 0.5)
        print(f"epoch {epoch} val take@0.5 {score['mean_bp']:.3f} bp n {score['n']}", flush=True)
        if score["n"] >= 2 and score["mean_bp"] > best:
            best = score["mean_bp"]
            wait = 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= PATIENCE:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return {
        "val_proba": _proba(model, x[val], device),
        "val_net": net[val],
        "test_proba": _proba(model, x[test], device),
        "test_net": net[test],
        "train_n": int(train.sum()),
    }


def _taken_from_proba(proba: np.ndarray, net: np.ndarray, threshold: float) -> dict[str, float]:
    taken = net[proba >= threshold] * 1e4
    if len(taken) < 2:
        return {"n": int(len(taken)), "mean_bp": float("nan"), "se_bp": float("nan")}
    return {
        "n": int(len(taken)),
        "mean_bp": float(taken.mean()),
        "se_bp": float(taken.std(ddof=1) / np.sqrt(len(taken))),
    }


def _network(book, channels, index, val_start, test_start) -> dict:
    ok = (
        np.isfinite(book["net"])
        & (book["time"] >= WINDOW - 1)
        & np.isfinite(channels[book["time"]]).all(axis=1)
    )
    time = book["time"][ok]
    net = book["net"][ok]
    done = index[book["exit"][ok]]
    signal = index[time]
    x = windows_at(channels, time)
    finite_x = np.isfinite(x).all(axis=(1, 2))
    time = time[finite_x]
    net = net[finite_x]
    done = done[finite_x]
    signal = signal[finite_x]
    x = x[finite_x]
    train = done < val_start
    val = (signal >= val_start) & (done < test_start)
    test = signal >= test_start
    if train.sum() < 50 or val.sum() < 20:
        return {"skipped": True, "train": int(train.sum()), "val": int(val.sum())}

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(SEED)
    model = TakePass(WINDOW).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=LR)
    y = (net > 0).astype(np.float32)
    pos = float(y[train].mean())
    weight = torch.tensor([(1.0 - pos) / max(pos, 1e-3)], device=device)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=weight)
    best = -1e9
    best_state = None
    wait = 0
    for epoch in range(EPOCHS):
        model.train()
        order = np.flatnonzero(train)
        np.random.default_rng(SEED + epoch).shuffle(order)
        for start in range(0, len(order), BATCH):
            rows = order[start : start + BATCH]
            xb = torch.from_numpy(x[rows]).to(device)
            yb = torch.from_numpy(y[rows]).to(device)
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()
        score = _taken_bp(model, x[val], net[val], device, threshold=0.5)
        print(f"epoch {epoch} val take@0.5 {score['mean_bp']:.3f} bp n {score['n']}", flush=True)
        if score["mean_bp"] > best:
            best = score["mean_bp"]
            wait = 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= PATIENCE:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    threshold, val_score = _choose_threshold(model, x[val], net[val], device)
    test_score = _taken_bp(model, x[test], net[test], device, threshold)
    return {
        "threshold": threshold,
        "val": val_score,
        "test": test_score,
        "train_n": int(train.sum()),
    }


@torch.no_grad()
def _proba(model, x, device) -> np.ndarray:
    model.eval()
    parts = []
    for start in range(0, len(x), BATCH):
        xb = torch.from_numpy(x[start : start + BATCH]).to(device)
        parts.append(torch.sigmoid(model(xb)).cpu().numpy())
    return np.concatenate(parts) if parts else np.empty(0)


def _taken_bp(model, x, net, device, threshold: float) -> dict[str, float]:
    proba = _proba(model, x, device)
    taken = net[proba >= threshold] * 1e4
    if len(taken) < 2:
        return {"n": int(len(taken)), "mean_bp": float("nan"), "se_bp": float("nan")}
    return {
        "n": int(len(taken)),
        "mean_bp": float(taken.mean()),
        "se_bp": float(taken.std(ddof=1) / np.sqrt(len(taken))),
    }


def _choose_threshold(model, x, net, device) -> tuple[float, dict[str, float]]:
    best_t = 0.0
    best = _taken_bp(model, x, net, device, 0.0)
    for threshold in np.linspace(0.3, 0.7, 9):
        score = _taken_bp(model, x, net, device, float(threshold))
        if score["n"] >= 30 and score["mean_bp"] > best["mean_bp"]:
            best = score
            best_t = float(threshold)
    return best_t, best


if __name__ == "__main__":
    main()

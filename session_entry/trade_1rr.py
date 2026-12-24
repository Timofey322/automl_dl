"""Trade the signed main-move forecast with equal take and stop.

The forecast is made at the previous session close. Entry is the first mid
close of the next session. Take and stop sit the same distance from entry.
If both are touched in one minute, the stop fills. An open trade closes at
the session end. Net return pays the entry spread and the exit spread.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import RUN_DIR  # noqa: E402
from range_regression import (  # noqa: E402
    ASSETS,
    WINDOW,
    build_samples,
    fit,
    load_panel,
    minute_channels,
    predict,
    reconstruct,
    scale_known,
    scores,
    session_table,
    signed_move,
    split_stamps,
)

MIN_R_SPREADS = 3.0


def main() -> None:
    print("loading bid and ask", flush=True)
    panel = load_panel()
    channels = minute_channels(panel)
    sessions = session_table(panel)
    packed = build_trade_samples(channels, sessions, panel["index"])
    x, y, today, stamps = packed["x"], packed["y"], packed["today"], packed["stamps"]
    print(f"sessions {len(stamps)} from {stamps[0]} to {stamps[-1]}", flush=True)
    val_start, test_start = split_stamps(stamps)
    train = stamps < val_start
    val = (stamps >= val_start) & (stamps < test_start)
    test = stamps >= test_start
    x = scale_known(x, train)
    model, best_epoch = fit(
        x[train], y[train], today[train], x[val], y[val], today[val]
    )
    device = next(model.parameters()).device
    pred_legs = reconstruct(
        torch.from_numpy(predict(model, x, device)),
        torch.from_numpy(np.asarray(today, dtype=np.float32)),
    ).numpy()
    pred = signed_move(pred_legs)
    today_signed = signed_move(today)
    report = {
        "rule": (
            "1RR from the next session open. Direction is the larger predicted excursion. "
            "Take and stop equal that predicted strength. Same-minute dual hit is a stop. "
            "Unfilled trades exit at the session close. Cost is entry spread plus exit spread. "
            f"Skip when strength is below {MIN_R_SPREADS:.0f} entry spreads."
        ),
        "best_epoch": best_epoch,
        "forecast": {
            "val": scores(model, x[val], y[val], today[val], y[train]),
            "test": scores(model, x[test], y[test], today[test], y[train]),
        },
        "pred_median_abs_bp": {
            "val": float(np.median(np.abs(pred[val]))),
            "test": float(np.median(np.abs(pred[test]))),
        },
        "val": books(panel, packed, pred, today_signed, val),
        "test": books(panel, packed, pred, today_signed, test),
    }
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    path = RUN_DIR / "trade_1rr.json"
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    (RUN_DIR / "main_move.json").write_text(
        json.dumps(report["forecast"], indent=2), encoding="utf-8"
    )
    print(json.dumps(report, indent=2), flush=True)


def build_trade_samples(channels, sessions, index) -> dict:
    xs, ys, todays, stamps = [], [], [], []
    next_start, next_end = [], []
    ups = sessions[[f"up_{name}" for name in ASSETS]].to_numpy(np.float32)
    downs = sessions[[f"down_{name}" for name in ASSETS]].to_numpy(np.float32)
    legs = np.stack([ups, downs], axis=-1)
    for i in range(len(sessions) - 1):
        end = int(sessions["end"].iloc[i])
        start = end - WINDOW + 1
        window = channels[start : end + 1]
        label = legs[i + 1]
        known = legs[i]
        if (
            not np.isfinite(window).all()
            or not np.isfinite(label).all()
            or not np.isfinite(known).all()
        ):
            continue
        xs.append(window.T)
        ys.append(label)
        todays.append(known)
        stamps.append(index[end])
        next_start.append(int(sessions["start"].iloc[i + 1]))
        next_end.append(int(sessions["end"].iloc[i + 1]))
    built_x, built_y, built_today, built_stamps = build_samples(channels, sessions, index)
    if len(built_stamps) != len(stamps):
        raise RuntimeError("trade samples drifted from the regression samples")
    return {
        "x": built_x,
        "y": built_y,
        "today": built_today,
        "stamps": built_stamps,
        "next_start": np.asarray(next_start, dtype=np.int32),
        "next_end": np.asarray(next_end, dtype=np.int32),
    }


def books(panel, packed, pred, today, mask) -> dict:
    idx = np.flatnonzero(mask)
    return {
        "n_sessions": int(mask.sum()),
        "model_strength": score_book(panel, packed, pred, idx, use_pred_strength=True),
        "model_direction_yesterday_strength": score_book(
            panel, packed, pred, idx, use_pred_strength=False, strength=today
        ),
        "yesterday": score_book(
            panel, packed, today, idx, use_pred_strength=True
        ),
        "always_long_yesterday_strength": score_book(
            panel,
            packed,
            np.ones_like(today),
            idx,
            use_pred_strength=False,
            strength=today,
        ),
    }


def score_book(panel, packed, direction, idx, *, use_pred_strength: bool, strength=None) -> dict:
    nets = []
    reasons = []
    skipped = 0
    for row in idx:
        start = int(packed["next_start"][row])
        end = int(packed["next_end"][row])
        for asset in range(len(ASSETS)):
            signed = float(direction[row, asset])
            side = 1 if signed > 0 else -1 if signed < 0 else 0
            size = abs(signed) if use_pred_strength else abs(float(strength[row, asset]))
            trade = simulate_one(panel, asset, side, size, start, end)
            if trade is None:
                skipped += 1
                continue
            net, reason = trade
            nets.append(net)
            reasons.append(reason)
    return summarize(np.asarray(nets, dtype=np.float64), np.asarray(reasons, dtype=np.int32), skipped)


def simulate_one(panel, asset: int, side: int, strength_bp: float, start: int, end: int):
    trade = simulate_path(panel, asset, side, strength_bp, start, end)
    if trade is None:
        return None
    net, reason, _ = trade
    return net, reason


def simulate_path(panel, asset: int, side: int, strength_bp: float, start: int, end: int):
    if side == 0 or not np.isfinite(strength_bp) or strength_bp <= 0:
        return None
    entry = float(panel["close"][start, asset])
    spread_in = float(panel["spread"][start, asset])
    if not np.isfinite(entry) or not np.isfinite(spread_in) or spread_in < 0:
        return None
    risk = entry * strength_bp / 10000.0
    if risk < MIN_R_SPREADS * spread_in * entry:
        return None
    take = entry + side * risk
    stop = entry - side * risk
    for i in range(start + 1, end + 1):
        hi = float(panel["high"][i, asset])
        lo = float(panel["low"][i, asset])
        if not np.isfinite(hi) or not np.isfinite(lo):
            return None
        hit_stop = hi >= stop if side < 0 else lo <= stop
        hit_take = lo <= take if side < 0 else hi >= take
        if hit_stop:
            return net_bp(side, entry, stop, spread_in, float(panel["spread"][i, asset])), 0, i
        if hit_take:
            return net_bp(side, entry, take, spread_in, float(panel["spread"][i, asset])), 1, i
    exit_px = float(panel["close"][end, asset])
    return net_bp(side, entry, exit_px, spread_in, float(panel["spread"][end, asset])), 2, end


COMMISSION_BP = 1.05  # round trip


def net_bp(side: int, entry: float, exit_px: float, spread_in: float, spread_out: float) -> float:
    if not np.isfinite(exit_px) or not np.isfinite(spread_out):
        return float("nan")
    # Prices are mids, so each leg costs half of its spread.
    gross = side * (exit_px / entry - 1.0)
    return 10000.0 * (gross - 0.5 * (spread_in + max(spread_out, 0.0))) - COMMISSION_BP


def summarize(nets: np.ndarray, reasons: np.ndarray, skipped: int) -> dict:
    finite = np.isfinite(nets)
    nets = nets[finite]
    reasons = reasons[finite]
    n = int(len(nets))
    if n == 0:
        return {"trades": 0, "skipped": skipped}
    mean = float(nets.mean())
    se = float(nets.std(ddof=1) / np.sqrt(n)) if n > 1 else float("nan")
    return {
        "trades": n,
        "skipped": skipped,
        "mean_net_bp": mean,
        "se_bp": se,
        "median_net_bp": float(np.median(nets)),
        "hit_take": float(np.mean(reasons == 1)),
        "hit_stop": float(np.mean(reasons == 0)),
        "session_exit": float(np.mean(reasons == 2)),
        "sum_net_bp": float(nets.sum()),
    }


if __name__ == "__main__":
    main()

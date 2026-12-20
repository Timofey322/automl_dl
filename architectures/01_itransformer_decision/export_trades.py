"""Export test-session trades and a downsampled price path for the chart."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import RUN_DIR  # noqa: E402
from range_regression import (  # noqa: E402
    ASSETS,
    fit,
    load_panel,
    minute_channels,
    predict,
    reconstruct,
    scale_known,
    session_table,
    signed_move,
    split_stamps,
)
from trade_1rr import MIN_R_SPREADS, build_trade_samples, net_bp  # noqa: E402

BUCKETS = 48


def main() -> None:
    panel = load_panel()
    channels = minute_channels(panel)
    sessions = session_table(panel)
    packed = build_trade_samples(channels, sessions, panel["index"])
    x, y, today, stamps = packed["x"], packed["y"], packed["today"], packed["stamps"]
    val_start, test_start = split_stamps(stamps)
    train = stamps < val_start
    val = (stamps >= val_start) & (stamps < test_start)
    test = stamps >= test_start
    x = scale_known(x, train)
    model, best_epoch = fit(x[train], y[train], today[train], x[val], y[val], today[val])
    device = next(model.parameters()).device
    pred = signed_move(
        reconstruct(
            torch.from_numpy(predict(model, x, device)),
            torch.from_numpy(np.asarray(today, dtype=np.float32)),
        ).numpy()
    )
    rows = np.flatnonzero(test)
    dates = []
    trades = {name: [] for name in ASSETS}
    for row in rows:
        start = int(packed["next_start"][row])
        end = int(packed["next_end"][row])
        stamp = panel["index"][start].tz_convert("America/New_York")
        dates.append(stamp.strftime("%Y-%m-%d"))
        for asset, name in enumerate(ASSETS):
            trades[name].append(trade_record(panel, asset, float(pred[row, asset]), start, end))
    payload = {
        "best_epoch": best_epoch,
        "sessions": dates,
        "assets": list(ASSETS),
        "trades": trades,
        "summary": summarize(trades),
    }
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    path = RUN_DIR / "backtest_trades.json"
    path.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
    print(json.dumps(payload["summary"], indent=2), flush=True)
    print(f"wrote {path} sessions {len(dates)}", flush=True)


def trade_record(panel, asset: int, signed: float, start: int, end: int) -> dict:
    side = 1 if signed > 0 else -1
    strength = abs(signed)
    entry = float(panel["close"][start, asset])
    spread_in = float(panel["spread"][start, asset])
    risk = entry * strength / 10000.0
    take = entry + side * risk
    stop = entry - side * risk
    exit_i = end
    exit_px = float(panel["close"][end, asset])
    reason = "session"
    if strength > 0 and risk >= MIN_R_SPREADS * spread_in * entry:
        for i in range(start + 1, end + 1):
            hi = float(panel["high"][i, asset])
            lo = float(panel["low"][i, asset])
            hit_stop = hi >= stop if side < 0 else lo <= stop
            hit_take = lo <= take if side < 0 else hi >= take
            if hit_stop:
                exit_i, exit_px, reason = i, stop, "stop"
                break
            if hit_take:
                exit_i, exit_px, reason = i, take, "take"
                break
    spread_out = float(panel["spread"][exit_i, asset])
    net = net_bp(side, entry, exit_px, spread_in, spread_out)
    bars = ohlc(panel, asset, start, end, BUCKETS)
    exit_bucket = int(round((exit_i - start) / max(end - start, 1) * (BUCKETS - 1)))
    return {
        "side": side,
        "entry": round(entry, 2),
        "take": round(take, 2),
        "stop": round(stop, 2),
        "exit": round(exit_px, 2),
        "reason": reason,
        "net": round(float(net), 2),
        "exit_i": exit_bucket,
        "bars": bars,
    }


def ohlc(panel, asset: int, start: int, end: int, buckets: int) -> list[list[float]]:
    edges = np.linspace(start, end + 1, buckets + 1).astype(int)
    bars = []
    for left, right in zip(edges[:-1], edges[1:]):
        right = max(right, left + 1)
        sl = slice(left, min(right, end + 1))
        bars.append(
            [
                round(float(panel["close"][left, asset]), 2),
                round(float(np.nanmax(panel["high"][sl, asset])), 2),
                round(float(np.nanmin(panel["low"][sl, asset])), 2),
                round(float(panel["close"][min(right, end + 1) - 1, asset]), 2),
            ]
        )
    return bars


def summarize(trades: dict) -> dict:
    nets = []
    reasons = {"take": 0, "stop": 0, "session": 0}
    for rows in trades.values():
        for trade in rows:
            nets.append(trade["net"])
            reasons[trade["reason"]] += 1
    arr = np.asarray(nets, dtype=np.float64)
    return {
        "trades": int(len(arr)),
        "mean_net_bp": round(float(arr.mean()), 2),
        "take": reasons["take"],
        "stop": reasons["stop"],
        "session": reasons["session"],
    }


if __name__ == "__main__":
    main()

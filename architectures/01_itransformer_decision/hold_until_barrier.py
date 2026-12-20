"""Rescore the chosen test trades with no session-end exit.

Each trade stays open until take or stop. If both print in one minute, the
stop fills. Trades still open at the last bar are reported separately.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import RUN_DIR  # noqa: E402
from range_regression import load_panel, minute_channels, signed_move  # noqa: E402
from search_take import (  # noqa: E402
    build_samples,
    context_channels,
    forecast,
    refit,
    session_table,
    split_masks,
)
from trade_1rr import MIN_R_SPREADS, net_bp, simulate_one  # noqa: E402

PARAMS = {
    "d_model": 512,
    "window": 336,
    "batch": 64,
    "n_layers": 2,
    "n_heads": 8,
    "dropout": 0.12589618240251113,
    "lr": 0.00039013818410402217,
    "weight_decay": 6.990555312525427e-05,
    "residual": False,
}
BEST_EPOCH = 15


def main() -> None:
    print("loading bid and ask", flush=True)
    panel = load_panel()
    channels = minute_channels(panel)
    sessions = session_table(panel, min_len=672)
    data = build_samples(channels, context_channels(panel), sessions, panel["index"], PARAMS["window"])
    split = split_masks(data["stamps"])
    model = refit(data, split, PARAMS, BEST_EPOCH)
    legs = forecast(model, model.scaled_x[split["test"]], data["today"][split["test"]], False)
    signed = signed_move(legs)
    idx = np.flatnonzero(split["test"])
    held = []
    capped = []
    for local, row in enumerate(idx):
        start = int(data["next_start"][row])
        end = int(data["next_end"][row])
        for asset in range(4):
            value = float(signed[local, asset])
            side = 1 if value > 0 else -1
            strength = abs(value)
            capped.append(simulate_one(panel, asset, side, strength, start, end))
            held.append(hold(panel, asset, side, strength, start))
    report = {
        "rule": (
            "same test forecasts; no exit at session close; "
            "hold until take or stop; same-minute dual hit is a stop"
        ),
        "session_exit": summarize_capped(capped),
        "hold_until_barrier": summarize_held(held),
    }
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    path = RUN_DIR / "hold_until_barrier.json"
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


def hold(panel, asset: int, side: int, strength_bp: float, start: int):
    entry = float(panel["close"][start, asset])
    spread_in = float(panel["spread"][start, asset])
    if side == 0 or not np.isfinite(strength_bp) or strength_bp <= 0:
        return None
    if not np.isfinite(entry) or not np.isfinite(spread_in) or spread_in < 0:
        return None
    risk = entry * strength_bp / 10000.0
    if risk < MIN_R_SPREADS * spread_in * entry:
        return None
    take = entry + side * risk
    stop = entry - side * risk
    high = panel["high"][start + 1 :, asset]
    low = panel["low"][start + 1 :, asset]
    if side > 0:
        hit_stop = low <= stop
        hit_take = high >= take
    else:
        hit_stop = high >= stop
        hit_take = low <= take
    either = hit_stop | hit_take
    if not np.any(either):
        last = len(panel["close"]) - 1
        exit_px = float(panel["close"][last, asset])
        net = net_bp(side, entry, exit_px, spread_in, float(panel["spread"][last, asset]))
        return {
            "reason": "open",
            "net": net,
            "bars": int(last - start),
            "sessions": sessions_spanned(panel, start, last),
        }
    offset = int(np.argmax(either))
    exit_i = start + 1 + offset
    if bool(hit_stop[offset]):
        reason, exit_px = "stop", stop
    else:
        reason, exit_px = "take", take
    net = net_bp(side, entry, exit_px, spread_in, float(panel["spread"][exit_i, asset]))
    return {
        "reason": reason,
        "net": net,
        "bars": int(exit_i - start),
        "sessions": sessions_spanned(panel, start, exit_i),
    }


def sessions_spanned(panel, start: int, end: int) -> int:
    local = panel["index"][start : end + 1].tz_convert("America/New_York")
    day = local.normalize()
    evening = np.asarray(local.hour) >= 18
    session = day + np.asarray(evening).astype("timedelta64[D]")
    return int(len(np.unique(session)))


def summarize_capped(trades) -> dict:
    reasons = []
    nets = []
    for trade in trades:
        if trade is None:
            continue
        net, reason = trade
        nets.append(net)
        reasons.append(reason)
    reasons = np.asarray(reasons)
    nets = np.asarray(nets, dtype=np.float64)
    n = len(nets)
    return {
        "trades": int(n),
        "take_rate": float(np.mean(reasons == 1)),
        "stop_rate": float(np.mean(reasons == 0)),
        "session_exit_rate": float(np.mean(reasons == 2)),
        "mean_net_bp": float(nets.mean()),
        "se_bp": float(nets.std(ddof=1) / np.sqrt(n)),
    }


def summarize_held(trades) -> dict:
    rows = [trade for trade in trades if trade is not None]
    reasons = np.asarray([trade["reason"] for trade in rows])
    nets = np.asarray([trade["net"] for trade in rows], dtype=np.float64)
    bars = np.asarray([trade["bars"] for trade in rows], dtype=np.float64)
    sessions = np.asarray([trade["sessions"] for trade in rows], dtype=np.float64)
    resolved = reasons != "open"
    n = len(rows)
    out = {
        "trades": int(n),
        "take_rate": float(np.mean(reasons == "take")),
        "stop_rate": float(np.mean(reasons == "stop")),
        "still_open_rate": float(np.mean(reasons == "open")),
        "still_open": int(np.sum(reasons == "open")),
        "mean_net_bp_marked_at_end": float(nets.mean()),
        "se_bp_marked_at_end": float(nets.std(ddof=1) / np.sqrt(n)),
        "median_open_minutes": float(np.median(bars)),
        "p90_open_minutes": float(np.quantile(bars, 0.9)),
        "max_open_minutes": float(bars.max()),
        "median_sessions": float(np.median(sessions)),
        "max_sessions": float(sessions.max()),
    }
    if np.any(resolved):
        resolved_nets = nets[resolved]
        out["resolved_trades"] = int(resolved.sum())
        out["resolved_take_rate"] = float(np.mean(reasons[resolved] == "take"))
        out["resolved_mean_net_bp"] = float(resolved_nets.mean())
        out["resolved_se_bp"] = float(resolved_nets.std(ddof=1) / np.sqrt(len(resolved_nets)))
    return out


if __name__ == "__main__":
    main()

"""Export test trades that pass the fixed confidence threshold."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import RUN_DIR  # noqa: E402
from export_trades import BUCKETS, ohlc  # noqa: E402
from range_regression import ASSETS, load_panel, minute_channels, signed_move  # noqa: E402
from restore_protocol import BEST_EPOCH, PARAMS  # noqa: E402
from search_take import (  # noqa: E402
    build_samples,
    confidence,
    context_channels,
    forecast,
    refit,
    session_table,
    split_masks,
)
from trade_1rr import MIN_R_SPREADS, net_bp  # noqa: E402

THRESHOLD = 0.0412909546867013


def main() -> None:
    panel = load_panel()
    channels = minute_channels(panel)
    context = context_channels(panel)
    sessions = session_table(panel, min_len=672)
    data = build_samples(channels, context, sessions, panel["index"], PARAMS["window"])
    split = split_masks(data["stamps"])
    model = refit(data, split, PARAMS, BEST_EPOCH)
    legs = forecast(model, model.scaled_x[split["test"]], data["today"][split["test"]], False)
    signed = signed_move(legs)
    conf = confidence(legs)
    idx = np.flatnonzero(split["test"])
    dates = []
    trades = {name: [] for name in ASSETS}
    for local, row in enumerate(idx):
        start = int(data["next_start"][row])
        end = int(data["next_end"][row])
        stamp = panel["index"][start].tz_convert("America/New_York")
        dates.append(stamp.strftime("%Y-%m-%d"))
        for asset, name in enumerate(ASSETS):
            trades[name].append(
                record(panel, asset, float(signed[local, asset]), float(conf[local, asset]), start, end)
            )
    issued = [trade for rows in trades.values() for trade in rows if trade["issued"]]
    nets = np.asarray([trade["net"] for trade in issued], dtype=np.float64)
    summary = {
        "threshold": THRESHOLD,
        "opportunities": int(sum(len(rows) for rows in trades.values())),
        "issued": len(issued),
        "skipped": int(sum(len(rows) for rows in trades.values()) - len(issued)),
        "take": int(sum(trade["reason"] == "take" for trade in issued)),
        "stop": int(sum(trade["reason"] == "stop" for trade in issued)),
        "session": int(sum(trade["reason"] == "session" for trade in issued)),
        "mean_net_bp": round(float(nets.mean()), 2),
        "sum_net_bp": round(float(nets.sum()), 1),
    }
    payload = {
        "sessions": dates,
        "assets": list(ASSETS),
        "trades": trades,
        "summary": summary,
        "first_issued": {
            name: next((i for i, trade in enumerate(rows) if trade["issued"]), 0)
            for name, rows in trades.items()
        },
    }
    path = RUN_DIR / "backtest_trades_fixed.json"
    path.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


def record(panel, asset, signed, conf, start, end) -> dict:
    bars = ohlc(panel, asset, start, end, BUCKETS)
    issued = conf >= THRESHOLD
    side = 1 if signed > 0 else -1
    base = {"issued": issued, "confidence": round(conf, 4), "side": side, "bars": bars}
    if not issued:
        return base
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
    exit_bucket = int(round((exit_i - start) / max(end - start, 1) * (BUCKETS - 1)))
    base.update(
        {
            "entry": round(entry, 2),
            "take": round(take, 2),
            "stop": round(stop, 2),
            "exit": round(exit_px, 2),
            "reason": reason,
            "net": round(float(net), 2),
            "exit_i": exit_bucket,
        }
    )
    return base


if __name__ == "__main__":
    main()

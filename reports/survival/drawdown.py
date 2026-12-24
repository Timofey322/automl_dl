"""Max drawdown and longest stop streak of the chosen seed-0 model."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2] / "session_entry"
sys.path.insert(0, str(ROOT))

from range_regression import ASSETS, load_panel, minute_channels  # noqa: E402
from run_itransformer import PARAMS  # noqa: E402
from search_take import (  # noqa: E402
    build_samples,
    context_channels,
    fit_trial,
    forecast_parts,
    issued_mask,
    scale_known,
    session_table,
    split_masks,
    trade_outcomes,
)

OUT = Path(__file__).resolve().parent / "drawdown.json"


def main() -> None:
    print("loading bid and ask", flush=True)
    panel = load_panel()
    channels = minute_channels(panel)
    context = context_channels(panel)
    sessions = session_table(panel, min_len=672)
    data = build_samples(panel, channels, context, sessions, panel["index"], PARAMS["window"], PARAMS["horizon"])
    split = split_masks(data["stamps"])
    model, epoch, val_score, threshold = fit_trial(panel, data, split, PARAMS)
    x = scale_known(data["x"], split["train"])
    legs, side = forecast_parts(model, x[split["test"]], data["today"][split["test"]], False)
    book = trade_outcomes(panel, data, split["test"], legs, side, threshold)
    taken = issued_mask(book, threshold)
    nets = book["nets"][taken]
    # trade_outcomes stores take=1, otherwise 0. Recover the stop from the sign of a full loss
    # only after replaying the exit. Rebuild reasons from the same walk.
    reasons = replay_reasons(panel, data, split["test"], legs, side, taken)
    equity = np.cumsum(nets)
    peak = np.maximum.accumulate(equity)
    drawdown = equity - peak
    max_dd = float(drawdown.min()) if len(drawdown) else 0.0
    dd_end = int(np.argmin(drawdown)) if len(drawdown) else 0
    dd_start = int(np.argmax(equity[: dd_end + 1])) if len(equity) else 0
    streak = 0
    best_streak = 0
    streak_end = 0
    for i, reason in enumerate(reasons):
        if reason == "stop":
            streak += 1
            if streak > best_streak:
                best_streak = streak
                streak_end = i
        else:
            streak = 0
    dates = []
    for row in np.flatnonzero(split["test"]):
        start = int(data["entry_start"][row])
        stamp = str(panel["index"][start].tz_convert("America/New_York").date())
        dates.extend([stamp] * len(ASSETS))
    dates = np.asarray(dates)[taken]
    mean = float(nets.mean())
    se = float(nets.std(ddof=1) / np.sqrt(len(nets)))
    report = {
        "epoch": int(epoch),
        "val_score": float(val_score),
        "threshold": float(threshold),
        "issued": int(len(nets)),
        "mean_net_bp": mean,
        "se_bp": se,
        "profit_covers_one_se": bool(mean > se),
        "profit_covers_two_se": bool(mean > 2.0 * se),
        "sum_net_bp": float(nets.sum()),
        "max_drawdown_bp": max_dd,
        "drawdown_peak_date": str(dates[dd_start]),
        "drawdown_trough_date": str(dates[dd_end]),
        "max_stop_streak": int(best_streak),
        "stop_streak_end_date": str(dates[streak_end]) if best_streak else None,
        "stops": int(sum(reason == "stop" for reason in reasons)),
        "takes": int(sum(reason == "take" for reason in reasons)),
        "session_exits": int(sum(reason == "session" for reason in reasons)),
    }
    OUT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


def replay_reasons(panel, data, mask, legs, side, taken) -> list[str]:
    from search_take import signed_side
    from trade_1rr import simulate_one

    signed = signed_side(legs, side)
    reasons = []
    cursor = 0
    for local, row in enumerate(np.flatnonzero(mask)):
        start = int(data["entry_start"][row])
        end = int(data["horizon_end"][row])
        for asset in range(len(ASSETS)):
            if not taken[cursor]:
                cursor += 1
                continue
            value = float(signed[local, asset])
            side = 1 if value > 0 else -1
            trade = simulate_one(panel, asset, side, abs(value), start, end)
            reason = {0: "stop", 1: "take", 2: "session"}[trade[1]]
            reasons.append(reason)
            cursor += 1
    return reasons


if __name__ == "__main__":
    main()

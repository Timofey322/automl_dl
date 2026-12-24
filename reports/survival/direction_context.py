"""Label-only checks for the one-sided short book. No model fit."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2] / "session_entry"
sys.path.insert(0, str(ROOT))

from range_regression import ASSETS, load_panel, minute_channels  # noqa: E402
from run_itransformer import PARAMS  # noqa: E402
from search_take import build_samples, context_channels, session_table, split_masks  # noqa: E402

OUT = Path(__file__).resolve().parent / "direction_context.json"


def side_stats(y: np.ndarray) -> dict:
    up = y[..., 0].reshape(-1)
    down = y[..., 1].reshape(-1)
    return {
        "n": int(up.size),
        "down_stronger": float((down > up).mean()),
        "median_up": float(np.median(up)),
        "median_down": float(np.median(down)),
        "mean_up": float(up.mean()),
        "mean_down": float(down.mean()),
        "std_up": float(up.std()),
        "std_down": float(down.std()),
        "corr_up_down": float(np.corrcoef(up, down)[0, 1]),
    }


def main() -> None:
    panel = load_panel()
    channels = minute_channels(panel)
    context = context_channels(panel)
    sessions = session_table(panel, min_len=672)
    data = build_samples(panel, channels, context, sessions, panel["index"], PARAMS["window"], PARAMS["horizon"])
    split = split_masks(data["stamps"])
    report = {"window": PARAMS["window"], "splits": {}}
    for name in ("train", "val", "test"):
        y = data["y"][split[name]]
        today = data["today"][split[name]]
        y_short = y[..., 1] > y[..., 0]
        yday_short = today[..., 1] > today[..., 0]
        row = {
            "next": side_stats(y),
            "yesterday": side_stats(today),
            "yesterday_same_side": float((y_short == yday_short).mean()),
            "always_short_hit": float(y_short.mean()),
        }
        report["splits"][name] = row
        print(name, json.dumps(row), flush=True)
    # Close-to-close session return sign, to compare with excursion side.
    close = panel["close"]
    signs = {name: [] for name in ("train", "val", "test")}
    for name in signs:
        idx = np.flatnonzero(split[name])
        for row in idx:
            start = int(data["entry_start"][row])
            end = int(data["horizon_end"][row])
            ret = close[end] / close[start] - 1.0
            signs[name].append(ret)
        arr = np.stack(signs[name])
        report["splits"][name]["horizon_close_down"] = float((arr < 0).mean())
        report["splits"][name]["median_session_return_bp"] = float(np.median(arr) * 10000.0)
        print(
            name,
            "horizon_close_down",
            report["splits"][name]["horizon_close_down"],
            "median_ret_bp",
            report["splits"][name]["median_session_return_bp"],
            flush=True,
        )
    OUT.write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

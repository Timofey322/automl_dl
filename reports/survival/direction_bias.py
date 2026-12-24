"""Measure whether the chosen model separates side from the size of the move."""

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
    forecast,
    scale_known,
    session_table,
    split_masks,
)

OUT = Path(__file__).resolve().parent / "direction_bias.json"


def describe(name: str, up: np.ndarray, down: np.ndarray, y_up: np.ndarray, y_down: np.ndarray) -> dict:
    gap = down - up
    actual = y_down - y_up
    pred_short = down > up
    actual_short = y_down > y_up
    row = {
        "n": int(up.size),
        "pred_down_stronger": float(pred_short.mean()),
        "actual_down_stronger": float(actual_short.mean()),
        "direction_hit": float((pred_short == actual_short).mean()),
        "median_pred_up": float(np.median(up)),
        "median_pred_down": float(np.median(down)),
        "median_pred_gap_down_minus_up": float(np.median(gap)),
        "std_pred_gap": float(gap.std()),
        "median_actual_up": float(np.median(y_up)),
        "median_actual_down": float(np.median(y_down)),
        "corr_pred_up_down": float(np.corrcoef(up.reshape(-1), down.reshape(-1))[0, 1]),
        "corr_actual_up_down": float(np.corrcoef(y_up.reshape(-1), y_down.reshape(-1))[0, 1]),
    }
    print(name, json.dumps(row), flush=True)
    return row


def main() -> None:
    print("loading bid and ask", flush=True)
    panel = load_panel()
    channels = minute_channels(panel)
    context = context_channels(panel)
    sessions = session_table(panel, min_len=672)
    data = build_samples(panel, channels, context, sessions, panel["index"], PARAMS["window"], PARAMS["horizon"])
    split = split_masks(data["stamps"])
    y_train = data["y"][split["train"]]
    train_mean = y_train.mean(axis=(0, 1))
    print("train_mean_up_down", train_mean.tolist(), flush=True)
    model, epoch, val_score, threshold = fit_trial(panel, data, split, PARAMS)
    x = scale_known(data["x"], split["train"])
    report = {
        "train_mean_up": float(train_mean[0]),
        "train_mean_down": float(train_mean[1]),
        "best_epoch": int(epoch),
        "threshold": float(threshold),
        "val_score": float(val_score),
        "splits": {},
    }
    for name in ("train", "val", "test"):
        legs = forecast(model, x[split[name]], data["today"][split[name]], False)
        y = data["y"][split[name]]
        report["splits"][name] = describe(
            name,
            legs[..., 0],
            legs[..., 1],
            y[..., 0],
            y[..., 1],
        )
        # Per asset on test only, to see if the short bias is market-wide.
        if name == "test":
            assets = {}
            for j, asset in enumerate(ASSETS):
                assets[asset] = {
                    "pred_down_stronger": float((legs[:, j, 1] > legs[:, j, 0]).mean()),
                    "actual_down_stronger": float((y[:, j, 1] > y[:, j, 0]).mean()),
                    "median_gap": float(np.median(legs[:, j, 1] - legs[:, j, 0])),
                }
            report["test_assets"] = assets
            print("test_assets", json.dumps(assets), flush=True)
    OUT.write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

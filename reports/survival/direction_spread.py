"""How far the frozen forecast moves, and whether a constant mean matches it."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2] / "session_entry"
sys.path.insert(0, str(ROOT))

from range_regression import load_panel, minute_channels  # noqa: E402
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

OUT = Path(__file__).resolve().parent / "direction_spread.json"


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
    y_train = data["y"][split["train"]]
    mean = y_train.mean(axis=(0, 1))
    weight = model.range_head.weight.detach().cpu().numpy()
    bias = model.range_head.bias.detach().cpu().numpy()
    cosine = float(
        np.dot(weight[0], weight[1])
        / (np.linalg.norm(weight[0]) * np.linalg.norm(weight[1]) + 1e-12)
    )
    report = {
        "best_epoch": int(epoch),
        "threshold": float(threshold),
        "val_score": float(val_score),
        "head_bias_up": float(bias[0]),
        "head_bias_down": float(bias[1]),
        "head_weight_cosine": cosine,
        "head_weight_norm_up": float(np.linalg.norm(weight[0])),
        "head_weight_norm_down": float(np.linalg.norm(weight[1])),
        "train_mean_up": float(mean[0]),
        "train_mean_down": float(mean[1]),
        "splits": {},
    }
    print("head", json.dumps({k: report[k] for k in report if k != "splits"}), flush=True)
    for name in ("train", "val", "test"):
        legs = forecast(model, x[split[name]], data["today"][split[name]], False)
        y = data["y"][split[name]]
        up = legs[..., 0].reshape(-1)
        down = legs[..., 1].reshape(-1)
        strength = np.maximum(up, down)
        conf = np.abs(up - down) / np.maximum(strength, 1e-6)
        const = np.broadcast_to(mean, y.shape)
        row = {
            "std_pred_up": float(up.std()),
            "std_pred_down": float(down.std()),
            "std_pred_strength": float(strength.std()),
            "std_actual_up": float(y[..., 0].std()),
            "std_actual_down": float(y[..., 1].std()),
            "mae_model": float(np.mean(np.abs(legs - y))),
            "mae_train_mean": float(np.mean(np.abs(const - y))),
            "median_conf": float(np.median(conf)),
            "std_conf": float(conf.std()),
            "conf_min": float(conf.min()),
            "conf_max": float(conf.max()),
            "share_conf_above_threshold": float((conf >= threshold).mean()),
        }
        report["splits"][name] = row
        print(name, json.dumps(row), flush=True)
    OUT.write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

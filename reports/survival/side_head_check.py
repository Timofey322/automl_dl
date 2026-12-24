"""Side-head check after the signed forecast. Test is scored, not used to choose."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2] / "session_entry"
sys.path.insert(0, str(ROOT))

from range_regression import load_panel, minute_channels  # noqa: E402
from run_itransformer import PARAMS  # noqa: E402
from search_take import (  # noqa: E402
    build_samples,
    context_channels,
    fit_trial,
    forecast_parts,
    scale_known,
    session_table,
    split_masks,
)

OUT = Path(__file__).resolve().parent / "side_head_check.json"


def main() -> None:
    panel = load_panel()
    channels = minute_channels(panel)
    context = context_channels(panel)
    sessions = session_table(panel, min_len=672)
    data = build_samples(panel, channels, context, sessions, panel["index"], PARAMS["window"], PARAMS["horizon"])
    split = split_masks(data["stamps"])
    model, epoch, val_score, threshold = fit_trial(panel, data, split, PARAMS)
    x = scale_known(data["x"], split["train"])
    report = {
        "best_epoch": int(epoch),
        "val_score": float(val_score),
        "threshold": float(threshold),
        "splits": {},
    }
    for name in ("train", "val", "test"):
        legs, side = forecast_parts(model, x[split[name]], data["today"][split[name]], False)
        y = data["y"][split[name]]
        actual = y[..., 0] - y[..., 1]
        pred_long = side > 0.0
        actual_long = actual > 0.0
        row = {
            "forecast_long_share": float(pred_long.mean()),
            "actual_long_share": float(actual_long.mean()),
            "side_hit": float((pred_long == actual_long).mean()),
            "corr_side_actual": float(np.corrcoef(side.reshape(-1), actual.reshape(-1))[0, 1]),
            "median_abs_side_bp": float(np.median(np.abs(side))),
            "std_side_bp": float(side.std()),
            "median_width_up": float(np.median(legs[..., 0])),
            "median_width_down": float(np.median(legs[..., 1])),
            "corr_width_up_down": float(np.corrcoef(legs[..., 0].reshape(-1), legs[..., 1].reshape(-1))[0, 1]),
        }
        report["splits"][name] = row
        print(name, json.dumps(row), flush=True)
    OUT.write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

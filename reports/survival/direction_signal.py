"""Train and validation only: is the larger excursion predictable from known inputs?"""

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
    MA_PERIODS,
    N_CONTEXT,
    N_MINUTE,
    build_samples,
    context_channels,
    session_table,
    split_masks,
    trade_outcomes,
)

OUT = Path(__file__).resolve().parent / "direction_signal.json"


def corr(a: np.ndarray, b: np.ndarray) -> float:
    if a.std() < 1e-12 or b.std() < 1e-12:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def main() -> None:
    panel = load_panel()
    channels = minute_channels(panel)
    context = context_channels(panel)
    sessions = session_table(panel, min_len=672)
    data = build_samples(panel, channels, context, sessions, panel["index"], PARAMS["window"], PARAMS["horizon"])
    split = split_masks(data["stamps"])
    # Constant train-mean excursions: same scoring rule, threshold chosen on train.
    mean = data["y"][split["train"]].mean(axis=(0, 1))
    const = np.broadcast_to(mean.astype(np.float32), data["y"].shape).copy()
    const_side = const[..., 0] - const[..., 1]
    train_book = trade_outcomes(panel, data, split["train"], const[split["train"]], const_side[split["train"]])
    # Constant gap makes confidence identical, so the train rule keeps threshold 0
    # only when every eligible row has the same confidence. Score always-eligible.
    report = {
        "train_mean_up": float(mean[0]),
        "train_mean_down": float(mean[1]),
        "constant_side": "short" if mean[1] > mean[0] else "long",
        "splits": {},
    }
    for name in ("train", "val", "test"):
        y = data["y"][split[name]]
        signed = y[..., 0] - y[..., 1]
        today = data["today"][split[name]]
        yday = today[..., 0] - today[..., 1]
        # Window return of each asset: last close token is a return path, use sum of minute returns.
        window_ret = data["x"][split[name]][:, :4, :].sum(axis=2)
        # MA distance tokens sit after 12 minute tokens, 5 periods x 4 assets, value at last minute.
        ma = data["x"][split[name]][:, N_MINUTE : N_MINUTE + 4 * len(MA_PERIODS), -1]
        row = {}
        if name != "test":
            row = {
                "corr_next_signed_yesterday_signed": corr(signed.reshape(-1), yday.reshape(-1)),
                "corr_next_signed_window_return": corr(signed.reshape(-1), window_ret.reshape(-1)),
                "yesterday_side_hit": float(((yday > 0) == (signed > 0)).mean()),
                "window_return_side_hit": float(((window_ret > 0) == (signed > 0)).mean()),
                "ma_side_hit": {},
            }
            for p, period in enumerate(MA_PERIODS):
                dist = ma[:, p * 4 : (p + 1) * 4]
                row["ma_side_hit"][str(period)] = float(((dist > 0) == (signed > 0)).mean())
                row[f"corr_ma_{period}"] = corr(signed.reshape(-1), dist.reshape(-1))
        book = trade_outcomes(panel, data, split[name], const[split[name]], const_side[split[name]])
        taken = book["eligible"]
        nets = book["nets"][taken]
        row["constant_mean_short"] = {
            "eligible": int(taken.sum()),
            "mean_net_bp": float(nets.mean()) if len(nets) else float("nan"),
            "sum_net_bp": float(nets.sum()) if len(nets) else float("nan"),
            "take_rate": float(book["takes"][taken].mean()) if len(nets) else float("nan"),
        }
        report["splits"][name] = row
        print(name, json.dumps(row), flush=True)
    # Train threshold path is unused: constant confidence. Keep the train book size for the record.
    report["train_constant_eligible"] = int(train_book["eligible"].sum())
    OUT.write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

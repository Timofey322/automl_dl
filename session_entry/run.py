"""Train the chosen session-entry model and score the held-out test.

The forecast is made at the previous session close. The model predicts the
next session excursion up and down from the open. A trade is issued only when
the larger excursion covers the round-trip spread and the confidence is above
the train threshold. The threshold maximises train mean net bp per opportunity.
A skip scores 0. The test span is not used to choose the epoch or the threshold.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import RUN_DIR  # noqa: E402
from range_regression import load_panel, minute_channels  # noqa: E402
from search_take import (  # noqa: E402
    build_samples,
    context_channels,
    fit_trial,
    scale_known,
    score_split,
    session_table,
    split_masks,
)

PARAMS = {
    "d_model": 128,
    "window": 256,
    "batch": 64,
    "n_layers": 3,
    "n_heads": 2,
    "dropout": 0.06717545066995868,
    "lr": 0.0013220819963328779,
    "weight_decay": 3.645590650323936e-05,
    "residual": False,
}


def main() -> None:
    print("loading bid and ask", flush=True)
    panel = load_panel()
    channels = minute_channels(panel)
    context = context_channels(panel)
    sessions = session_table(panel, min_len=672)
    data = build_samples(channels, context, sessions, panel["index"], PARAMS["window"])
    split = split_masks(data["stamps"])
    model, best_epoch, best_score, threshold = fit_trial(panel, data, split, PARAMS)
    model.scaled_x = scale_known(data["x"], split["train"])
    report = {
        "algorithm": "session entry on the next cash session",
        "params": PARAMS,
        "best_epoch": int(best_epoch),
        "best_val_score": float(best_score),
        "threshold": float(threshold),
        "val": score_split(panel, model, data, split["val"], False, threshold),
        "test": score_split(panel, model, data, split["test"], False, threshold),
    }
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    path = RUN_DIR / "result.json"
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()

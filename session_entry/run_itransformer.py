"""Comparison only: the former iTransformer rule. The main algorithm is run.py.

The forecast is made at the previous session close. The model predicts the
next session excursion up and down from the open, and a signed side. A trade
is issued only when the predicted strength covers the round-trip spread and
the absolute side forecast is more than 10 percent of that strength. The seed
is chosen on the train fold. The test span is not used to choose the epoch,
the threshold, or the seed.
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
    choose_seed_on_train,
    context_channels,
    score_split,
    session_table,
    split_masks,
)

PARAMS = {
    "d_model": 256,
    "window": 336,
    "batch": 64,
    "n_layers": 2,
    "n_heads": 4,
    "dropout": 0.12978925391952176,
    "lr": 0.000922878042425007,
    "weight_decay": 0.00010545263933764904,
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
    model, chosen = choose_seed_on_train(panel, data, split, PARAMS)
    report = {
        "algorithm": "session entry on the next cash session, long or short from the side forecast",
        "params": PARAMS,
        "best_seed": int(chosen["seed"]),
        "best_epoch": int(chosen["best_epoch"]),
        "best_val_score": float(chosen["val_score"]),
        "train_score": float(chosen["train_score"]),
        "seed_choice": chosen["seeds"],
        "threshold": float(chosen["threshold"]),
        "val": score_split(panel, model, data, split["val"], PARAMS["residual"], chosen["threshold"]),
        "test": score_split(panel, model, data, split["test"], PARAMS["residual"], chosen["threshold"]),
    }
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    path = RUN_DIR / "result_itransformer.json"
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()

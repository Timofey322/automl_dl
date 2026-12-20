"""Research an adaptive entry threshold on the restored selective model.

The no-threshold book trades every opportunity. Fixed and adaptive thresholds
are compared on validation by mean net per opportunity, so a rule cannot win
only by trading less. The test span is scored after that choice.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import RUN_DIR  # noqa: E402
from range_regression import load_panel, minute_channels  # noqa: E402
from restore_protocol import BEST_EPOCH, PARAMS, outcomes  # noqa: E402
from search_take import (  # noqa: E402
    build_samples,
    context_channels,
    forecast,
    refit,
    session_table,
    split_masks,
)

ASSETS_N = 4
LOOKBACKS = (10, 20, 40)
FLOORS = (0.25, 0.50, 0.75)


def main() -> None:
    print("loading bid and ask", flush=True)
    panel = load_panel()
    channels = minute_channels(panel)
    context = context_channels(panel)
    sessions = session_table(panel, min_len=672)
    data = build_samples(channels, context, sessions, panel["index"], PARAMS["window"])
    split = split_masks(data["stamps"])
    model = refit(data, split, PARAMS, BEST_EPOCH)
    books = {}
    for name in ("train", "val", "test"):
        legs = forecast(model, model.scaled_x[split[name]], data["today"][split[name]], False)
        books[name] = outcomes(panel, data, split[name], legs)

    fixed = choose_fixed(books["train"])
    rules = {
        "all_trades": score_fixed(books, 0.0),
        "fixed_threshold": score_fixed(books, fixed),
    }
    for lookback in LOOKBACKS:
        for floor in FLOORS:
            key = f"adaptive_lb{lookback}_floor{int(floor * 100)}"
            rules[key] = score_adaptive(books, lookback, floor)

    chosen = max(rules, key=lambda name: rules[name]["val"]["mean_net_bp_per_opportunity"])
    report = {
        "model": PARAMS,
        "selection": "validation mean net bp per opportunity; skipped forecast scores 0",
        "fixed_threshold": fixed,
        "rules": rules,
        "chosen_on_val": chosen,
        "test_of_chosen": rules[chosen]["test"],
    }
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    path = RUN_DIR / "adaptive_threshold.json"
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(summary(report), indent=2), flush=True)


def choose_fixed(book: dict) -> float:
    best_threshold = 0.0
    best = float(book["nets"].mean())
    for quantile in np.linspace(0.0, 0.75, 16):
        threshold = float(np.quantile(book["conf"], quantile))
        taken = book["conf"] >= threshold
        value = float(np.where(taken, book["nets"], 0.0).mean())
        if value > best:
            best = value
            best_threshold = threshold
    return best_threshold


def score_fixed(books: dict, threshold: float) -> dict:
    return {
        "val": summarize(books["val"], books["val"]["conf"] >= threshold),
        "test": summarize(books["test"], books["test"]["conf"] >= threshold),
    }


def score_adaptive(books: dict, lookback: int, floor: float) -> dict:
    return {
        "val": summarize(books["val"], adaptive_mask(books["train"], books["val"], lookback, floor)),
        "test": summarize(
            books["test"],
            adaptive_mask(concat_books(books["train"], books["val"]), books["test"], lookback, floor),
        ),
    }


def concat_books(left: dict, right: dict) -> dict:
    return {key: np.concatenate([left[key], right[key]]) for key in ("nets", "takes", "conf", "covers")}


def adaptive_mask(history: dict, book: dict, lookback: int, floor: float) -> np.ndarray:
    """Threshold for a session uses only earlier outcomes."""
    past_conf = [history["conf"]]
    past_nets = [history["nets"]]
    taken = np.zeros(len(book["nets"]), dtype=bool)
    sessions = len(taken) // ASSETS_N
    for session in range(sessions):
        conf = np.concatenate(past_conf)
        nets = np.concatenate(past_nets)
        window = lookback * ASSETS_N
        conf_w = conf[-window:]
        nets_w = nets[-window:]
        threshold = pick_threshold(conf_w, nets_w, floor)
        sl = slice(session * ASSETS_N, (session + 1) * ASSETS_N)
        taken[sl] = book["conf"][sl] >= threshold
        past_conf.append(book["conf"][sl])
        past_nets.append(book["nets"][sl])
    return taken


def pick_threshold(conf: np.ndarray, nets: np.ndarray, floor: float) -> float:
    best_threshold = float(np.quantile(conf, 1.0 - floor))
    best = -1e18
    max_skip = 1.0 - floor
    for quantile in np.linspace(0.0, max_skip, 8):
        threshold = float(np.quantile(conf, quantile))
        taken = conf >= threshold
        if taken.mean() < floor:
            continue
        value = float(np.where(taken, nets, 0.0).mean())
        if value > best:
            best = value
            best_threshold = threshold
    return best_threshold


def summarize(book: dict, taken: np.ndarray) -> dict:
    issued = int(taken.sum())
    nets = book["nets"]
    issued_nets = nets[taken]
    n = int(len(taken))
    return {
        "opportunities": n,
        "issued": issued,
        "coverage": float(taken.mean()),
        "take_rate_issued": float(book["takes"][taken].mean()) if issued else float("nan"),
        "mean_net_bp_issued": float(issued_nets.mean()) if issued else float("nan"),
        "se_bp_issued": float(issued_nets.std(ddof=1) / np.sqrt(issued)) if issued > 1 else float("nan"),
        "sum_net_bp": float(issued_nets.sum()) if issued else 0.0,
        "mean_net_bp_per_opportunity": float(np.where(taken, nets, 0.0).mean()),
    }


def summary(report: dict) -> dict:
    rows = {}
    for name, rule in report["rules"].items():
        rows[name] = {
            "val_issued": rule["val"]["issued"],
            "val_net_per_trade": rule["val"]["mean_net_bp_issued"],
            "val_net_per_opportunity": rule["val"]["mean_net_bp_per_opportunity"],
            "test_issued": rule["test"]["issued"],
            "test_net_per_trade": rule["test"]["mean_net_bp_issued"],
            "test_se": rule["test"]["se_bp_issued"],
            "test_sum_net": rule["test"]["sum_net_bp"],
            "test_net_per_opportunity": rule["test"]["mean_net_bp_per_opportunity"],
        }
    return {"chosen_on_val": report["chosen_on_val"], "fixed_threshold": report["fixed_threshold"], "rules": rows}


if __name__ == "__main__":
    main()

"""Compare threshold formulas on the restored selective model.

Every formula sees only earlier outcomes. Validation mean net per opportunity
chooses the formula. The test span is scored after that choice.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from adaptive_threshold import choose_fixed, concat_books, summarize  # noqa: E402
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
        "all_trades": pack(books, lambda book, history: book["conf"] >= 0.0),
        "fixed": pack(books, lambda book, history: book["conf"] >= fixed),
        "slow_take_lb20_floor75": pack(
            books, lambda book, history: slow_mask(history, book, 20, 0.75, 0.10, "take")
        ),
        "slow_take_lb40_floor75": pack(
            books, lambda book, history: slow_mask(history, book, 40, 0.75, 0.10, "take")
        ),
        "slow_take_lb40_floor50": pack(
            books, lambda book, history: slow_mask(history, book, 40, 0.50, 0.10, "take")
        ),
        "slow_net_lb40_floor75": pack(
            books, lambda book, history: slow_mask(history, book, 40, 0.75, 0.10, "net")
        ),
        "slow_take_lb40_floor75_smooth05": pack(
            books, lambda book, history: slow_mask(history, book, 40, 0.75, 0.05, "take")
        ),
        "step_take_lb40_floor75": pack(
            books, lambda book, history: step_mask(history, book, 40, 0.75)
        ),
    }
    chosen = max(rules, key=lambda name: rules[name]["val"]["mean_net_bp_per_opportunity"])
    report = {
        "selection": "validation mean net bp per opportunity",
        "fixed_threshold": fixed,
        "chosen_on_val": chosen,
        "rules": rules,
    }
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    path = RUN_DIR / "threshold_versions.json"
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(compact(report), indent=2), flush=True)


def pack(books: dict, mask_fn) -> dict:
    return {
        "val": summarize(books["val"], mask_fn(books["val"], books["train"])),
        "test": summarize(books["test"], mask_fn(books["test"], concat_books(books["train"], books["val"]))),
    }


def slow_mask(history: dict, book: dict, lookback: int, floor: float, smooth: float, mode: str) -> np.ndarray:
    past_conf = [history["conf"]]
    past_nets = [history["nets"]]
    past_takes = [history["takes"]]
    level = float(np.quantile(history["conf"], 1.0 - floor))
    taken = np.zeros(len(book["nets"]), dtype=bool)
    sessions = len(taken) // ASSETS_N
    for session in range(sessions):
        candidate = candidate_threshold(
            np.concatenate(past_conf),
            np.concatenate(past_nets),
            np.concatenate(past_takes),
            lookback,
            floor,
            mode,
        )
        level = (1.0 - smooth) * level + smooth * candidate
        sl = slice(session * ASSETS_N, (session + 1) * ASSETS_N)
        taken[sl] = book["conf"][sl] >= level
        past_conf.append(book["conf"][sl])
        past_nets.append(book["nets"][sl])
        past_takes.append(book["takes"][sl])
    return taken


def step_mask(history: dict, book: dict, lookback: int, floor: float) -> np.ndarray:
    past_conf = [history["conf"]]
    past_takes = [history["takes"]]
    quantile = 1.0 - floor
    taken = np.zeros(len(book["nets"]), dtype=bool)
    sessions = len(taken) // ASSETS_N
    for session in range(sessions):
        conf = np.concatenate(past_conf)[-lookback * ASSETS_N :]
        takes = np.concatenate(past_takes)[-lookback * ASSETS_N :]
        recent = takes[-lookback * ASSETS_N :]
        if len(recent) and float(recent.mean()) < 0.5:
            quantile = min(quantile + 0.02, 1.0 - floor)
        else:
            quantile = max(quantile - 0.02, 0.0)
        level = float(np.quantile(conf, quantile))
        sl = slice(session * ASSETS_N, (session + 1) * ASSETS_N)
        taken[sl] = book["conf"][sl] >= level
        past_conf.append(book["conf"][sl])
        past_takes.append(book["takes"][sl])
    return taken


def candidate_threshold(conf, nets, takes, lookback: int, floor: float, mode: str) -> float:
    window = lookback * ASSETS_N
    conf_w = conf[-window:]
    nets_w = nets[-window:]
    takes_w = takes[-window:]
    high = conf_w >= np.quantile(conf_w, 1.0 - floor)
    if mode == "take":
        weak = float(takes_w[high].mean()) < 0.5 if np.any(high) else True
    else:
        weak = float(nets_w[high].mean()) < 0.0 if np.any(high) else True
    quantile = (1.0 - floor) + (0.10 if weak else 0.0)
    quantile = min(max(quantile, 0.0), 1.0 - floor)
    return float(np.quantile(conf_w, quantile))


def compact(report: dict) -> dict:
    rows = {}
    for name, rule in report["rules"].items():
        rows[name] = {
            "val_issued": rule["val"]["issued"],
            "val_net_per_opportunity": round(rule["val"]["mean_net_bp_per_opportunity"], 3),
            "test_issued": rule["test"]["issued"],
            "test_net_per_trade": round(rule["test"]["mean_net_bp_issued"], 3),
            "test_se": round(rule["test"]["se_bp_issued"], 3),
            "test_sum_net": round(rule["test"]["sum_net_bp"], 1),
            "test_net_per_opportunity": round(rule["test"]["mean_net_bp_per_opportunity"], 3),
            "test_take_rate": round(rule["test"]["take_rate_issued"], 3),
        }
    return {"chosen_on_val": report["chosen_on_val"], "rules": rows}


if __name__ == "__main__":
    main()

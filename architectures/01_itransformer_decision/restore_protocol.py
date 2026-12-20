"""Restore the previous selective model and test each paper rule on its own.

The model is the earlier winner: window 336, direct excursion forecast.
A rule is accepted only if validation coverage is at least 20%, the
confidence threshold stays below 0.90, and validation mean net exceeds
one standard error. The test span is scored after that choice.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import RUN_DIR  # noqa: E402
from range_regression import ASSETS, load_panel, minute_channels, signed_move  # noqa: E402
from search_take import (  # noqa: E402
    build_samples,
    confidence,
    context_channels,
    forecast,
    refit,
    session_table,
    split_masks,
)
from trade_1rr import simulate_one  # noqa: E402

PARAMS = {
    "d_model": 128,
    "window": 336,
    "batch": 64,
    "n_layers": 2,
    "n_heads": 2,
    "dropout": 0.04931196927736406,
    "lr": 0.0007429017441668473,
    "weight_decay": 2.8027964308265977e-05,
    "residual": False,
}
BEST_EPOCH = 9
MIN_COVERAGE = 0.20
MAX_THRESHOLD = 0.90


def main() -> None:
    print("loading bid and ask", flush=True)
    panel = load_panel()
    channels = minute_channels(panel)
    context = context_channels(panel)
    sessions = session_table(panel, min_len=672)
    data = build_samples(channels, context, sessions, panel["index"], PARAMS["window"])
    split = split_masks(data["stamps"])
    model = refit(data, split, PARAMS, BEST_EPOCH)
    legs = {
        name: forecast(model, model.scaled_x[split[name]], data["today"][split[name]], False)
        for name in ("train", "val", "test")
    }
    books = {name: outcomes(panel, data, split[name], legs[name]) for name in legs}
    base_threshold = choose_take_threshold(books["train"])
    net_threshold = choose_net_threshold(books["train"])
    rules = {
        "previous": evaluate(books, base_threshold, small_move=False, adaptive=False),
        "small_move": evaluate(books, base_threshold, small_move=True, adaptive=False),
        "adaptive": evaluate(books, base_threshold, small_move=False, adaptive=True),
        "net_threshold": evaluate(books, net_threshold, small_move=False, adaptive=False),
    }
    accepted = [
        name
        for name, rule in rules.items()
        if rule["val"]["passes_gates"]
    ]
    chosen = None
    if accepted:
        chosen = max(accepted, key=lambda name: rules[name]["val"]["mean_net_bp_issued"])
    report = {
        "model": PARAMS,
        "best_epoch": BEST_EPOCH,
        "gates": {
            "min_coverage": MIN_COVERAGE,
            "max_threshold": MAX_THRESHOLD,
            "mean_net_above_one_se": True,
        },
        "pred_median_strength_bp": {
            "val": float(np.median(np.maximum(legs["val"][..., 0], legs["val"][..., 1]))),
            "test": float(np.median(np.maximum(legs["test"][..., 0], legs["test"][..., 1]))),
        },
        "rules": rules,
        "accepted_on_val": accepted,
        "chosen": chosen,
    }
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    path = RUN_DIR / "restore_protocol.json"
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


def outcomes(panel, data, mask, legs) -> dict:
    signed = signed_move(legs)
    conf = confidence(legs).reshape(-1)
    strength = np.maximum(legs[..., 0], legs[..., 1]).reshape(-1)
    nets, takes, covers = [], [], []
    idx = np.flatnonzero(mask)
    cursor = 0
    for local, row in enumerate(idx):
        start = int(data["next_start"][row])
        end = int(data["next_end"][row])
        for asset in range(len(ASSETS)):
            value = float(signed[local, asset])
            side = 1 if value > 0 else -1
            trade = simulate_one(panel, asset, side, abs(value), start, end)
            spread_in = float(panel["spread"][start, asset]) * 10000.0
            spread_out = float(panel["spread"][end, asset]) * 10000.0
            covers.append(bool(strength[cursor] > spread_in + spread_out))
            if trade is None:
                nets.append(0.0)
                takes.append(0.0)
            else:
                net, reason = trade
                nets.append(float(net))
                takes.append(1.0 if reason == 1 else 0.0)
            cursor += 1
    return {
        "nets": np.asarray(nets, dtype=np.float64),
        "takes": np.asarray(takes, dtype=np.float64),
        "conf": conf,
        "covers": np.asarray(covers, dtype=bool),
    }


def choose_take_threshold(book: dict) -> float:
    score = np.where(book["takes"] == 1.0, 1.0, -1.0)
    best_threshold = 0.0
    best = float(score.mean())
    for quantile in np.linspace(0.0, 0.8, 9):
        threshold = float(np.quantile(book["conf"], quantile))
        taken = book["conf"] >= threshold
        value = float(np.where(taken, score, 0.0).mean())
        if value > best:
            best = value
            best_threshold = threshold
    return best_threshold


def choose_net_threshold(book: dict) -> float:
    best_threshold = 0.0
    best = float(book["nets"].mean())
    for quantile in np.linspace(0.0, 0.8, 9):
        threshold = float(np.quantile(book["conf"], quantile))
        if threshold >= MAX_THRESHOLD:
            continue
        taken = book["conf"] >= threshold
        if taken.mean() < MIN_COVERAGE:
            continue
        value = float(np.where(taken, book["nets"], 0.0).mean())
        if value > best:
            best = value
            best_threshold = threshold
    return best_threshold


def evaluate(books, threshold: float, *, small_move: bool, adaptive: bool) -> dict:
    return {
        "threshold": threshold,
        "small_move": small_move,
        "adaptive": adaptive,
        "val": score_rule(books, "val", threshold, small_move, adaptive),
        "test": score_rule(books, "test", threshold, small_move, adaptive),
    }


def score_rule(books, name: str, threshold: float, small_move: bool, adaptive: bool) -> dict:
    book = books[name]
    if adaptive:
        taken = adaptive_mask(books["train"], book, threshold, small_move)
    else:
        taken = book["conf"] >= threshold
        if small_move:
            taken = taken & book["covers"]
    issued = int(taken.sum())
    nets = book["nets"][taken]
    mean = float(nets.mean()) if issued else float("nan")
    se = float(nets.std(ddof=1) / np.sqrt(issued)) if issued > 1 else float("nan")
    coverage = float(taken.mean())
    passes = (
        issued > 1
        and coverage >= MIN_COVERAGE
        and threshold < MAX_THRESHOLD
        and np.isfinite(mean)
        and np.isfinite(se)
        and mean > se
    )
    return {
        "opportunities": int(len(taken)),
        "issued": issued,
        "coverage": coverage,
        "take_rate_issued": float(book["takes"][taken].mean()) if issued else float("nan"),
        "mean_net_bp_issued": mean,
        "se_bp_issued": se,
        "small_move_skips": int((~book["covers"]).sum()) if small_move else 0,
        "passes_gates": bool(passes) if name == "val" else None,
    }


def adaptive_mask(train: dict, book: dict, threshold: float, small_move: bool) -> np.ndarray:
    calib = train["conf"]
    alpha = float(np.mean(calib < threshold))
    alpha = min(max(alpha, 0.0), 0.8)
    taken = np.zeros(len(book["nets"]), dtype=bool)
    n_assets = len(ASSETS)
    for cursor in range(0, len(taken), n_assets):
        level = float(np.quantile(calib, alpha))
        sl = slice(cursor, cursor + n_assets)
        local = book["conf"][sl] >= level
        if small_move:
            local = local & book["covers"][sl]
        taken[sl] = local
        issued = book["nets"][sl][local]
        if len(issued):
            miss = float(np.mean(issued <= 0.0))
            alpha = min(max(alpha + 0.02 * (miss - 0.45), 0.0), 0.8)
    return taken


if __name__ == "__main__":
    main()

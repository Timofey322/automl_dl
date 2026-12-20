"""Validation sweep of SMT rules and the take-or-pass threshold. Test is scored once."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from barriers import simulate  # noqa: E402
from config import RUN_DIR  # noqa: E402
from events import find_events  # noqa: E402
from features import channel_cube  # noqa: E402
from run import _gap, _splits  # noqa: E402

from data import load_panel, split_bounds  # noqa: E402

SWINGS = (3, 5, 8)
TOLERANCES = (0, 1, 2)
LEGS = ("sweeper", "laggard")
TAKE_RS = (1.0, 1.5, 2.0)
BE_RS = (0.0, 0.5, 1.0)
MAX_BARS = (30, 60, 120)
MIN_SPREADS = (2.0, 3.0, 5.0)
THRESHOLDS = (0.0, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.80)


def main() -> None:
    print("loading bid and ask", flush=True)
    panel = load_panel()
    index = panel["index"]
    val_start, test_start = split_bounds(index)
    print(f"open minutes {len(index)}", flush=True)
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    path = RUN_DIR / "sweep_val.csv"
    rows: list[dict] = []
    cache: dict[tuple, dict] = {}
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = None
        for swing in SWINGS:
            for tolerance in TOLERANCES:
                for leg in LEGS:
                    key = (swing, tolerance, leg)
                    events = find_events(
                        panel["high"], panel["low"], swing, tolerance, leg
                    )
                    cache[key] = events
                    print(
                        f"events swing {swing} tol {tolerance} leg {leg} n {len(events['time'])}",
                        flush=True,
                    )
                    for take_r in TAKE_RS:
                        for be_r in BE_RS:
                            for max_bars in MAX_BARS:
                                for min_spreads in MIN_SPREADS:
                                    row = _score(
                                        events,
                                        panel,
                                        index,
                                        val_start,
                                        test_start,
                                        swing,
                                        tolerance,
                                        leg,
                                        take_r,
                                        be_r,
                                        max_bars,
                                        min_spreads,
                                    )
                                    rows.append(row)
                                    if writer is None:
                                        writer = csv.DictWriter(handle, fieldnames=list(row))
                                        writer.writeheader()
                                    writer.writerow(row)
                                    handle.flush()
    eligible = [row for row in rows if row["smt_val_n"] >= 200]
    winner = max(eligible, key=lambda row: row["smt_val_bp"])
    print(f"val winner {winner}", flush=True)
    test = _test_winner(winner, cache, panel, index, val_start, test_start)
    channels = channel_cube(panel["close"], panel["spread"], panel["volume"], index)
    base_events = cache[(3, 1, "sweeper")]
    base_book = _book_params(base_events, panel, 1.5, 1.0, 120, 3.0)
    win_events = cache[(winner["swing"], winner["tolerance"], winner["leg"])]
    win_book = _book_params(
        win_events,
        panel,
        winner["take_r"],
        winner["be_r"],
        winner["max_bars"],
        winner["min_spreads"],
    )
    thresholds = {
        "frozen": _threshold_sweep(base_book, channels, index, val_start, test_start),
        "val_winner": _threshold_sweep(win_book, channels, index, val_start, test_start),
    }
    summary = {
        "n_configs": len(rows),
        "val_winner": winner,
        "test_winner": test,
        "thresholds": thresholds,
        "positive_val": sum(1 for row in rows if row["smt_val_bp"] > 0),
        "beats_control": sum(1 for row in rows if row["beats_control"]),
    }
    (RUN_DIR / "sweep_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2), flush=True)


def _score(
    events,
    panel,
    index,
    val_start,
    test_start,
    swing,
    tolerance,
    leg,
    take_r,
    be_r,
    max_bars,
    min_spreads,
) -> dict:
    smt = _book_params(events, panel, take_r, be_r, max_bars, min_spreads, kind=1)
    control = _book_params(events, panel, take_r, be_r, max_bars, min_spreads, kind=0)
    smt_val = _splits(smt, index, val_start, test_start)["val"]
    ctrl_val = _splits(control, index, val_start, test_start)["val"]
    gap = _gap(smt_val, ctrl_val)
    return {
        "swing": swing,
        "tolerance": tolerance,
        "leg": leg,
        "take_r": take_r,
        "be_r": be_r,
        "max_bars": max_bars,
        "min_spreads": min_spreads,
        "smt_val_n": smt_val["n"],
        "smt_val_bp": smt_val["mean_bp"],
        "smt_val_se": smt_val["se_bp"],
        "ctrl_val_n": ctrl_val["n"],
        "ctrl_val_bp": ctrl_val["mean_bp"],
        "gap_bp": gap["smt_minus_control_bp"],
        "gap_se": gap["se_bp"],
        "beats_control": gap["smt_beats_control"],
    }


def _book_params(events, panel, take_r, be_r, max_bars, min_spreads, kind: int = 1):
    keep = events["kind"] == kind
    subset = {key: value[keep] for key, value in events.items()}
    trades = simulate(
        subset,
        panel["high"],
        panel["low"],
        panel["close"],
        panel["spread"],
        panel["index"],
        take_r,
        be_r,
        max_bars,
        min_spreads,
    )
    chosen = trades["event"]
    return {
        "time": subset["time"][chosen],
        "exit": trades["exit"],
        "net": trades["net"],
        "reason": trades["reason"],
    }


def _test_winner(winner, cache, panel, index, val_start, test_start) -> dict:
    events = cache[(winner["swing"], winner["tolerance"], winner["leg"])]
    smt = _book_params(
        events,
        panel,
        winner["take_r"],
        winner["be_r"],
        winner["max_bars"],
        winner["min_spreads"],
        kind=1,
    )
    control = _book_params(
        events,
        panel,
        winner["take_r"],
        winner["be_r"],
        winner["max_bars"],
        winner["min_spreads"],
        kind=0,
    )
    return {
        "smt": _splits(smt, index, val_start, test_start)["test"],
        "control": _splits(control, index, val_start, test_start)["test"],
    }


def _threshold_sweep(book, channels, index, val_start, test_start) -> dict:
    from run import _taken_from_proba, fit_take_pass

    fitted = fit_take_pass(book, channels, index, val_start, test_start)
    if fitted.get("skipped"):
        return fitted
    grid = []
    best = None
    for threshold in THRESHOLDS:
        val = _taken_from_proba(fitted["val_proba"], fitted["val_net"], threshold)
        row = {"threshold": threshold, "val": val}
        grid.append(row)
        if val["n"] >= 30 and (best is None or val["mean_bp"] > best["val"]["mean_bp"]):
            best = row
    if best is None:
        best = grid[0]
    test = _taken_from_proba(fitted["test_proba"], fitted["test_net"], best["threshold"])
    return {"grid": grid, "chosen_threshold": best["threshold"], "test": test}


if __name__ == "__main__":
    main()

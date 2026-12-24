"""Profit metric for the TimesFM price forecast.

R² vs random walk is forecast skill, not P&L. This script turns the saved
median price forecast into a signed trade and reports basis points after cost.

Rules on the test year, non-overlapping 1-hour holds (every bar) and
non-overlapping 3-hour holds (t % 3 == 0):

- always: take sign of the forecast, size 1
- edge: trade only when |predicted price move| >= round-trip cost

Outputs ``reports/timesfm_next3/pnl.csv``.

Usage:
    PYTHONPATH=scripts python scripts/timesfm_pnl.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

FRAME = Path("reports/timesfm_next3/test_frame.parquet")
OUT = Path("reports/timesfm_next3")
COSTS = (0.0, 0.0004, 0.0010)


def stats(rets: np.ndarray) -> dict[str, float]:
    if len(rets) == 0:
        return {
            "trades": 0,
            "mean_bp": np.nan,
            "se_bp": np.nan,
            "total_bp": np.nan,
            "hit_rate": np.nan,
            "sharpe": np.nan,
        }
    mean = float(rets.mean())
    se = float(rets.std(ddof=1) / np.sqrt(len(rets))) if len(rets) > 1 else np.nan
    hit = float(np.mean(rets > 0))
    sharpe = float(mean / rets.std(ddof=1) * np.sqrt(len(rets))) if rets.std(ddof=1) > 0 else np.nan
    return {
        "trades": int(len(rets)),
        "mean_bp": mean * 1e4,
        "se_bp": se * 1e4,
        "total_bp": float(rets.sum() * 1e4),
        "hit_rate": hit,
        "sharpe": sharpe,
    }


def score(frame: pd.DataFrame, horizon: int, sample: str, cost: float, edge: bool) -> dict:
    # Price-path PnL: predicted close / last close − 1, realized from y * vol.
    pred_move = frame[f"price_p{horizon}"] / frame["close"] - 1.0
    actual_move = np.expm1(frame[f"y{horizon}"] * frame["vol"])

    sign = np.sign(pred_move.to_numpy())
    sign[sign == 0] = 0.0
    take = sign != 0
    if edge:
        take &= np.abs(pred_move.to_numpy()) >= cost
    if sample == "phase0":
        # Non-overlapping holds inside each asset (every horizon-th bar).
        order = frame.groupby("asset", sort=False).cumcount().to_numpy()
        take &= (order % horizon) == 0

    pnl = sign[take] * actual_move.to_numpy()[take] - np.where(take, cost, 0.0)[take]
    row = {
        "horizon_h": horizon,
        "sample": sample,
        "rule": "edge" if edge else "always",
        "cost_bp": cost * 1e4,
        **stats(pnl),
    }
    # Economic edge before cost: mean signed actual on traded hours.
    if take.any():
        gross = sign[take] * actual_move.to_numpy()[take]
        row["gross_mean_bp"] = float(gross.mean() * 1e4)
        row["median_abs_pred_bp"] = float(np.median(np.abs(pred_move.to_numpy()[take])) * 1e4)
    else:
        row["gross_mean_bp"] = np.nan
        row["median_abs_pred_bp"] = np.nan
    return row


def main() -> None:
    frame = pd.read_parquet(FRAME)
    rows = []
    for horizon, sample in ((1, "all_hours"), (3, "phase0")):
        for cost in COSTS:
            for edge in (False, True):
                rows.append(score(frame, horizon, sample, cost, edge))
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "pnl.csv", index=False)
    show = table[
        [
            "horizon_h",
            "sample",
            "rule",
            "cost_bp",
            "trades",
            "gross_mean_bp",
            "mean_bp",
            "se_bp",
            "hit_rate",
            "median_abs_pred_bp",
        ]
    ]
    print(show.round(3).to_string(index=False))


if __name__ == "__main__":
    main()

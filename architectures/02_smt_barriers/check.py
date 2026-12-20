"""Synthetic checks for the swing rule and the barrier order."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from barriers import simulate  # noqa: E402
from events import swing_flags  # noqa: E402


def check_swing() -> None:
    high = np.array([1, 2, 3, 4, 9, 4, 3, 2, 1], dtype=float)
    low = high - 1.0
    is_high, _ = swing_flags(high, low)
    if not is_high[4] or is_high[3] or is_high[5]:
        raise AssertionError(f"swing high flags {is_high}")


def check_stop_before_take() -> None:
    # One short. The next bar touches both the stop and the take. Stop must win.
    n = 12
    high = np.full((n, 4), 100.0)
    low = np.full((n, 4), 99.0)
    close = np.full((n, 4), 99.5)
    spread = np.full((n, 4), 0.0001)
    high[6, 0] = 102.0
    low[6, 0] = 90.0
    index = pd.date_range("2024-06-11 14:00", periods=n, freq="min", tz="UTC")
    events = {
        "time": np.array([4], dtype=np.int32),
        "asset": np.array([0], dtype=np.int32),
        "side": np.array([-1], dtype=np.int32),
        "kind": np.array([1], dtype=np.int32),
        "stop": np.array([101.0]),
    }
    trades = simulate(events, high, low, close, spread, index)
    if len(trades["reason"]) != 1 or int(trades["reason"][0]) != 0:
        raise AssertionError(f"expected stop, got {trades}")
    if trades["net"][0] >= 0:
        raise AssertionError("a stop on a short must lose money after the spread")


if __name__ == "__main__":
    check_swing()
    check_stop_before_take()
    print("checks passed")

"""Main algorithm: HAR forecasts the session width, a ridge picks entry time and side.

Every 15 minutes the ridge values long, short and waiting after costs, and the
rule in policy.py enters when a side is worth more than waiting and than zero.
Each year is forecast by a model fitted on earlier years only. No seeds, epochs
or thresholds. The untouched 2016-2019 span is never scored here.

    python session_entry/run.py                 this rule
    python session_entry/run_itransformer.py    the former network, for comparison
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import evidence as ev  # noqa: E402
import policy  # noqa: E402
from config import RUN_DIR  # noqa: E402


def width_error(day, m, har, span) -> dict:
    """Absolute log error of HAR and of the median of earlier years."""
    real = np.log(np.maximum(np.maximum(m["up"], m["down"]), 1.0))
    constant = np.full(real.shape, np.nan)
    for year in np.unique(day.year):
        if (day.year < year).any():
            constant[day.year == year] = np.nanmedian(real[day.year < year], axis=0)
    rows = np.asarray((day >= span[0]) & (day < span[1])) & np.isfinite(har + real).all(1)
    base = np.abs(real - constant)[rows].mean(1)
    ours = np.abs(real - np.log(har))[rows].mean(1)
    return {"sessions": int(rows.sum()), "median": float(base.mean()), "har": float(ours.mean()),
            "gain": ev.nw(base - ours)}


def main() -> None:
    trades, day, m, har = policy.main(["--block", "dev"])
    report = {
        "algorithm": "HAR width, ridge policy over long, short and wait, checked every 15 minutes",
        "width": {name: width_error(day, m, har, ev.BLOCKS[name]) for name in trades},
        "trades": trades,
    }
    path = RUN_DIR / "result.json"
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("\nwidth", json.dumps(report["width"], indent=2), f"\nsaved {path}", flush=True)


if __name__ == "__main__":
    main()

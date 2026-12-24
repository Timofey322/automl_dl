"""Build ``data/raw/forexfactory/events.parquet`` from saved Forex Factory weeks.

Each file in ``data/raw/forexfactory/weeks`` is one calendar week. A row is the
release clock in unix seconds, currency, impact, name, actual, forecast and
previous, taken from the Forex Factory calendar page. The HTML host answers
HTTP 403 to a plain client, so this script does not download. It only assembles
the week files that are already on disk.

Usage:
    python scripts/fetch_forexfactory.py
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import pandas as pd

OUT = Path("data/raw/forexfactory")
WEEKS = OUT / "weeks"


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def load_weeks() -> pd.DataFrame:
    paths = sorted(WEEKS.glob("*.json"))
    if not paths:
        raise SystemExit(f"no week files in {WEEKS}")
    rows: list[dict] = []
    for path in paths:
        payload = json.loads(path.read_text(encoding="utf-8"))
        rows.extend(payload)
    frame = pd.DataFrame(rows)
    frame["time"] = pd.to_datetime(frame["time"], unit="s", utc=True)
    frame["source"] = "forexfactory"
    frame = frame.drop_duplicates(["time", "currency", "event"], keep="last")
    return frame.sort_values("time")


def main() -> None:
    frame = load_weeks()
    OUT.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(OUT / "events.parquet", index=False)
    usd = frame[(frame["currency"] == "USD") & (frame["impact"] == "high")].copy()
    usd["month"] = usd["time"].dt.strftime("%Y-%m")
    counts = usd.groupby("month").size()
    months = pd.period_range("2021-01", "2026-11", freq="M").astype(str)
    window = counts.reindex(months, fill_value=0)
    missing = [month for month, n in window.items() if int(n) == 0]
    log(
        f"events {len(frame)} usd-high {len(usd)} "
        f"{frame['time'].min()} .. {frame['time'].max()}"
    )
    log(f"usd-high months {int((window > 0).sum())}/{len(window)} missing {missing}")
    if missing:
        raise SystemExit(f"months without a USD high-impact release: {missing}")


if __name__ == "__main__":
    main()

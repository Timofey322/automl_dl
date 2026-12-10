"""Download hourly taker flow (spot klines) and perpetual funding for the four assets.

Saves data/raw/<ASSET>-USDT/flow_1h.parquet and funding.parquet.
"""

from __future__ import annotations

import time
from pathlib import Path

import ccxt
import pandas as pd

ASSETS = ("BTC", "ETH", "BNB", "SOL")
START = pd.Timestamp("2021-01-01", tz="UTC")
END = pd.Timestamp("2026-11-15 08:00", tz="UTC")
HOUR_MS = 3_600_000


def fetch_flow(spot: ccxt.binance, asset: str) -> pd.DataFrame:
    rows = []
    cursor = int(START.timestamp() * 1000)
    end = int(END.timestamp() * 1000)
    while cursor < end:
        batch = spot.publicGetKlines(
            {"symbol": f"{asset}USDT", "interval": "1h", "startTime": cursor, "limit": 1000}
        )
        if not batch:
            break
        rows.extend(batch)
        cursor = int(batch[-1][0]) + HOUR_MS
    frame = pd.DataFrame(
        rows,
        columns=[
            "open_time",
            "open",
            "high",
            "low",
            "close",
            "volume",
            "close_time",
            "quote_volume",
            "trades",
            "taker_buy_base",
            "taker_buy_quote",
            "ignore",
        ],
    )
    frame.index = pd.to_datetime(frame["open_time"].astype("int64"), unit="ms", utc=True)
    frame = frame[["volume", "quote_volume", "trades", "taker_buy_base", "taker_buy_quote"]]
    frame = frame.astype(float)
    frame = frame[~frame.index.duplicated()].sort_index()
    return frame.loc[frame.index < END]


def fetch_funding(perp: ccxt.binanceusdm, asset: str) -> pd.DataFrame:
    rows = []
    cursor = int(START.timestamp() * 1000)
    end = int(END.timestamp() * 1000)
    while cursor < end:
        batch = perp.fetch_funding_rate_history(f"{asset}/USDT:USDT", since=cursor, limit=1000)
        if not batch:
            break
        rows.extend((item["timestamp"], item["fundingRate"]) for item in batch)
        last = int(batch[-1]["timestamp"])
        if last < cursor:
            break
        cursor = last + 1
    frame = pd.DataFrame(rows, columns=["time", "funding_rate"])
    frame.index = pd.to_datetime(frame["time"], unit="ms", utc=True)
    frame = frame[["funding_rate"]].astype(float)
    frame = frame[~frame.index.duplicated()].sort_index()
    return frame.loc[frame.index < END]


def main() -> None:
    spot = ccxt.binance({"enableRateLimit": True})
    perp = ccxt.binanceusdm({"enableRateLimit": True})
    for asset in ASSETS:
        folder = Path("data/raw") / f"{asset}-USDT"
        folder.mkdir(parents=True, exist_ok=True)
        started = time.perf_counter()
        flow = fetch_flow(spot, asset)
        flow.to_parquet(folder / "flow_1h.parquet")
        funding = fetch_funding(perp, asset)
        funding.to_parquet(folder / "funding.parquet")
        print(
            f"{asset}: flow {len(flow):,} rows {flow.index.min()} .. {flow.index.max()}, "
            f"funding {len(funding):,} rows {funding.index.min()} .. {funding.index.max()} "
            f"in {time.perf_counter() - started:.0f}s",
            flush=True,
        )


if __name__ == "__main__":
    main()

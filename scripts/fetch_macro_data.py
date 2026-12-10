"""Download daily closes of non-crypto benchmarks and crypto from Yahoo Finance.

Writes ``data/raw/yahoo/{name}_1d.parquet`` with a single ``close`` column. Brent is
used instead of WTI because the WTI front-month future traded below zero in April 2020.
Crypto comes from the same source so that the daily comparison uses one data vendor
and a longer history than the Binance files.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import yfinance as yf

SERIES = {
    "SPX": "^GSPC",
    "EURUSD": "EURUSD=X",
    "GOLD": "GC=F",
    "BRENT": "BZ=F",
    "BTC": "BTC-USD",
    "ETH": "ETH-USD",
    "BNB": "BNB-USD",
    "SOL": "SOL-USD",
}
START = "2000-01-01"
OUT = Path("data/raw/yahoo")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for name, ticker in SERIES.items():
        frame = yf.download(ticker, start=START, interval="1d", auto_adjust=True, progress=False)
        close = frame["Close"].squeeze().rename("close").astype(float)
        close.index = pd.to_datetime(close.index, utc=True)
        close = close[close > 0].dropna()
        close.to_frame().to_parquet(OUT / f"{name}_1d.parquet")
        print(
            f"{name:7s} {ticker:9s} {len(close):6d} rows {close.index[0].date()} .. "
            f"{close.index[-1].date()}"
        )


if __name__ == "__main__":
    main()

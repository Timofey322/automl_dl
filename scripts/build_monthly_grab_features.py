"""Build causal grab feature frames month-by-month and cache to disk."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from automl_dl.data import BinanceOHLCVStore
from automl_dl.liquidity import build_grab_feature_frame

DATA = Path("data")
SYMBOL = "BTC/USDT"
SAFE = "BTC-USDT"


def main(since: str = "2024-01", until: str = "2024-10") -> None:
    store = BinanceOHLCVStore(DATA)
    candles = store.load(SYMBOL, "1m")
    candles.index = pd.to_datetime(candles.index, utc=True)
    feat_dir = DATA / "raw" / SAFE / "trade_features"
    out_dir = DATA / "raw" / SAFE / "grab_features"
    out_dir.mkdir(parents=True, exist_ok=True)

    for period in pd.period_range(since, until, freq="M"):
        out_path = out_dir / f"{period}_1m.parquet"
        if out_path.exists():
            print(f"[skip] {period}")
            continue
        trade_path = feat_dir / f"{period}_1m.parquet"
        if not trade_path.exists():
            print(f"[missing trade features] {period}")
            continue
        start = pd.Timestamp(period.start_time, tz="UTC")
        end = pd.Timestamp(period.end_time, tz="UTC") + pd.Timedelta(seconds=1)
        c = candles.loc[(candles.index >= start) & (candles.index < end)]
        bars = pd.read_parquet(trade_path).sort_index()
        bars.index = pd.to_datetime(bars.index, utc=True)
        print(f"[{period}] candles={len(c):,} trades_bars={len(bars):,}...")
        frame = build_grab_feature_frame(c, bars)
        tmp = out_path.with_suffix(".tmp.parquet")
        frame.to_parquet(tmp)
        tmp.replace(out_path)
        print(f"[{period}] wrote {out_path} strong={int(frame['strong_grab'].sum())}")


if __name__ == "__main__":
    main()

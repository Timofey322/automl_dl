from __future__ import annotations

import hashlib
import http.client
import io
import time
import urllib.error
import urllib.request
import zipfile
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd

from automl_dl.data.market_data import OHLCV_COLUMNS

BINANCE_VISION_KLINES_URL = "https://data.binance.vision/data/spot/monthly/klines"
BINANCE_VISION_AGGTRADES_URL = "https://data.binance.vision/data/spot/monthly/aggTrades"
# Backward-compatible alias used by older call sites/tests.
BINANCE_VISION_URL = BINANCE_VISION_KLINES_URL

AGGTRADE_COLUMNS = [
    "agg_trade_id",
    "price",
    "quantity",
    "first_trade_id",
    "last_trade_id",
    "timestamp",
    "is_buyer_maker",
    "is_best_match",
]


def _archive_symbol(symbol: str) -> str:
    return symbol.replace("/", "").upper()


def _timestamp_unit(timestamps: pd.Series) -> Literal["us", "ms"]:
    # Binance Vision uses microseconds for Spot data from 2025 onward.
    return "us" if timestamps.max() >= 100_000_000_000_000 else "ms"


def _parse_kline_csv(payload: bytes) -> pd.DataFrame:
    frame = pd.read_csv(
        io.BytesIO(payload),
        header=None,
        usecols=range(6),
        names=OHLCV_COLUMNS,
    )
    timestamps = pd.to_numeric(frame.pop("timestamp"), errors="raise")
    unit = _timestamp_unit(timestamps)
    frame.index = pd.to_datetime(
        timestamps.to_numpy(dtype=np.int64),
        unit=unit,
        utc=True,
    )
    frame.index.name = "timestamp"
    return frame.astype(float).sort_index()


def _parse_aggtrades_csv(payload: bytes) -> pd.DataFrame:
    frame = pd.read_csv(
        io.BytesIO(payload),
        header=None,
        names=AGGTRADE_COLUMNS,
        usecols=range(len(AGGTRADE_COLUMNS)),
    )
    timestamps = pd.to_numeric(frame.pop("timestamp"), errors="raise")
    unit = _timestamp_unit(timestamps)
    frame.index = pd.to_datetime(
        timestamps.to_numpy(dtype=np.int64),
        unit=unit,
        utc=True,
    )
    frame.index.name = "timestamp"
    frame["price"] = frame["price"].astype(float)
    frame["quantity"] = frame["quantity"].astype(float)
    frame["agg_trade_id"] = frame["agg_trade_id"].astype("int64")
    frame["first_trade_id"] = frame["first_trade_id"].astype("int64")
    frame["last_trade_id"] = frame["last_trade_id"].astype("int64")
    frame["is_buyer_maker"] = frame["is_buyer_maker"].astype(bool)
    frame["is_best_match"] = frame["is_best_match"].astype(bool)
    return frame.sort_index()


def aggtrades_to_ohlcv(trades: pd.DataFrame, rule: str = "1min") -> pd.DataFrame:
    """Rebuild OHLCV bars from aggregated trades."""
    if trades.empty:
        return pd.DataFrame(columns=["open", "high", "low", "close", "volume"])
    price = trades["price"]
    quantity = trades["quantity"]
    ohlcv = pd.DataFrame(
        {
            "open": price.resample(rule).first(),
            "high": price.resample(rule).max(),
            "low": price.resample(rule).min(),
            "close": price.resample(rule).last(),
            "volume": quantity.resample(rule).sum(),
        }
    )
    return ohlcv.dropna(subset=["open", "high", "low", "close"])


@dataclass
class BinanceVisionBackfill:
    root: Path
    retries: int = 5
    timeout_seconds: int = 60
    large_timeout_seconds: int = 600
    chunk_size: int = 1 << 20

    def __post_init__(self) -> None:
        self.root = Path(self.root)

    def path_for(self, symbol: str, timeframe: str = "1m") -> Path:
        safe_symbol = symbol.replace("/", "-")
        timeframe_slug = "1mo" if timeframe == "1M" else timeframe
        return self.root / "raw" / safe_symbol / f"{timeframe_slug}.parquet"

    def aggtrades_path_for(self, symbol: str, month: pd.Period | str) -> Path:
        safe_symbol = symbol.replace("/", "-")
        month_slug = str(pd.Period(month, freq="M"))
        return self.root / "raw" / safe_symbol / "aggtrades" / f"{month_slug}.parquet"

    def _download(self, url: str, *, timeout_seconds: int | None = None) -> bytes:
        timeout = self.timeout_seconds if timeout_seconds is None else timeout_seconds
        last_error: Exception | None = None
        for attempt in range(self.retries):
            try:
                request = urllib.request.Request(
                    url,
                    headers={"User-Agent": "automl-dl-research/0.1"},
                )
                with urllib.request.urlopen(request, timeout=timeout) as response:
                    chunks: list[bytes] = []
                    while True:
                        chunk = response.read(self.chunk_size)
                        if not chunk:
                            break
                        chunks.append(chunk)
                    return b"".join(chunks)
            except (
                urllib.error.URLError,
                TimeoutError,
                http.client.IncompleteRead,
                ConnectionError,
                OSError,
            ) as error:
                last_error = error
                if attempt + 1 < self.retries:
                    time.sleep(2**attempt)
        raise RuntimeError(f"Could not download {url}") from last_error

    def _download_checked_zip(self, url: str, filename: str, *, large: bool = False) -> bytes:
        timeout = self.large_timeout_seconds if large else self.timeout_seconds
        archive = self._download(url, timeout_seconds=timeout)
        checksum_text = self._download(f"{url}.CHECKSUM")
        expected_checksum = checksum_text.decode("utf-8").split()[0].lower()
        actual_checksum = hashlib.sha256(archive).hexdigest()
        if actual_checksum != expected_checksum:
            raise ValueError(f"Checksum mismatch for {filename}")
        return archive

    def _read_single_csv(self, archive: bytes, filename: str) -> bytes:
        with zipfile.ZipFile(io.BytesIO(archive)) as zipped:
            csv_names = [name for name in zipped.namelist() if name.endswith(".csv")]
            if not csv_names:
                raise ValueError(f"Expected a CSV in {filename}, found none")
            expected_csv = filename.removesuffix(".zip") + ".csv"
            # Some Vision months ship a duplicate nested path (fsx-data/...); prefer root CSV.
            preferred = [
                name
                for name in csv_names
                if name == expected_csv or name.endswith("/" + expected_csv)
            ]
            if preferred:
                chosen = min(preferred, key=len)
            elif len(csv_names) == 1:
                chosen = csv_names[0]
            else:
                root_level = [name for name in csv_names if "/" not in name and "\\" not in name]
                if len(root_level) == 1:
                    chosen = root_level[0]
                else:
                    raise ValueError(f"Expected one CSV in {filename}, found {csv_names}")
            return zipped.read(chosen)

    def fetch_month(
        self,
        symbol: str,
        month: pd.Period,
        *,
        timeframe: str = "1m",
    ) -> pd.DataFrame:
        archive_symbol = _archive_symbol(symbol)
        filename = f"{archive_symbol}-{timeframe}-{month}.zip"
        url = f"{BINANCE_VISION_KLINES_URL}/{archive_symbol}/{timeframe}/{filename}"
        archive = self._download_checked_zip(url, filename)
        return _parse_kline_csv(self._read_single_csv(archive, filename))

    def fetch_aggtrades_month(
        self,
        symbol: str,
        month: pd.Period | str,
        *,
        persist: bool = True,
    ) -> pd.DataFrame:
        period = pd.Period(month, freq="M")
        path = self.aggtrades_path_for(symbol, period)
        if path.exists():
            frame = pd.read_parquet(path).sort_index()
            frame.index = pd.to_datetime(frame.index, utc=True)
            return frame

        archive_symbol = _archive_symbol(symbol)
        filename = f"{archive_symbol}-aggTrades-{period}.zip"
        url = f"{BINANCE_VISION_AGGTRADES_URL}/{archive_symbol}/{filename}"
        archive = self._download_checked_zip(url, filename, large=True)
        frame = _parse_aggtrades_csv(self._read_single_csv(archive, filename))
        if persist:
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary_path = path.with_suffix(".tmp.parquet")
            frame.to_parquet(temporary_path)
            temporary_path.replace(path)
        return frame

    def backfill(
        self,
        symbol: str,
        *,
        start: datetime,
        timeframe: str = "1m",
    ) -> pd.DataFrame:
        if start.tzinfo is None:
            raise ValueError("start must be timezone-aware")
        path = self.path_for(symbol, timeframe)
        if not path.exists():
            raise FileNotFoundError(f"{path} does not exist; fetch recent data through CCXT first")

        existing = pd.read_parquet(path).sort_index()
        existing.index = pd.to_datetime(existing.index, utc=True)
        start_utc = pd.Timestamp(start.astimezone(UTC))
        first_existing = existing.index.min()
        if first_existing <= start_utc:
            return existing

        first_month = start_utc.tz_localize(None).to_period("M")
        last_month = (first_existing - pd.Timedelta(nanoseconds=1)).tz_localize(None).to_period("M")
        months = pd.period_range(first_month, last_month, freq="M")
        history = [self.fetch_month(symbol, month, timeframe=timeframe) for month in months]
        combined = pd.concat([*history, existing]).sort_index()
        combined = combined.loc[~combined.index.duplicated(keep="last")]

        temporary_path = path.with_suffix(".tmp.parquet")
        combined.to_parquet(temporary_path)
        temporary_path.replace(path)
        return combined

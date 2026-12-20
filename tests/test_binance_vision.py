from __future__ import annotations

import io
import zipfile
from pathlib import Path

import pandas as pd
import pytest

from automl_dl.data.binance_vision import (
    BinanceVisionBackfill,
    _parse_aggtrades_csv,
    _parse_kline_csv,
    aggtrades_to_ohlcv,
)


@pytest.mark.parametrize(
    ("timestamp", "expected"),
    [
        (1_609_459_200_000, "2021-01-01 00:00:00+00:00"),
        (1_735_689_600_000_000, "2025-01-01 00:00:00+00:00"),
    ],
)
def test_parse_kline_csv_supports_milliseconds_and_microseconds(
    timestamp: int,
    expected: str,
) -> None:
    payload = f"{timestamp},100,102,99,101,12.5,{timestamp},0,0,0,0,0\n".encode()

    frame = _parse_kline_csv(payload)

    assert frame.index[0] == pd.Timestamp(expected)
    assert frame.iloc[0]["close"] == 101.0


def test_parse_aggtrades_csv_and_rebuild_ohlcv() -> None:
    payload = (
        b"1,100.0,0.5,10,11,1609459200000,true,true\n"
        b"2,101.0,1.5,12,13,1609459201000,false,true\n"
        b"3,99.5,0.25,14,14,1609459260000,true,false\n"
    )
    trades = _parse_aggtrades_csv(payload)
    assert list(trades.columns) == [
        "agg_trade_id",
        "price",
        "quantity",
        "first_trade_id",
        "last_trade_id",
        "is_buyer_maker",
        "is_best_match",
    ]
    assert trades.index[0] == pd.Timestamp("2021-01-01 00:00:00+00:00")
    assert bool(trades.iloc[0]["is_buyer_maker"]) is True
    assert bool(trades.iloc[2]["is_best_match"]) is False

    candles = aggtrades_to_ohlcv(trades, rule="1min")
    assert len(candles) == 2
    assert candles.iloc[0]["open"] == 100.0
    assert candles.iloc[0]["high"] == 101.0
    assert candles.iloc[0]["volume"] == 2.0


def test_read_single_csv_prefers_root_entry_when_zip_has_duplicates(tmp_path: Path) -> None:
    root_csv = b"root,1\n"
    nested_csv = b"nested,2\n"
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as zipped:
        zipped.writestr("BTCUSDT-aggTrades-2021-12.csv", root_csv)
        zipped.writestr(
            "fsx-data/collector_data/data/spot/monthly/aggTrades/BTCUSDT/"
            "BTCUSDT-aggTrades-2021-12.csv",
            nested_csv,
        )
    vision = BinanceVisionBackfill(tmp_path)
    payload = vision._read_single_csv(buffer.getvalue(), "BTCUSDT-aggTrades-2021-12.zip")
    assert payload == root_csv

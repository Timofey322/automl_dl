from __future__ import annotations

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import forexfactory as ff  # noqa: E402
import pandas as pd  # noqa: E402


def test_parse_number_reads_percent_and_suffix() -> None:
    assert ff.parse_number("0.2%") == 0.2
    assert ff.parse_number("<0.25%") == 0.25
    assert ff.parse_number("263K") == 263_000
    assert math.isnan(ff.parse_number(""))
    assert math.isnan(ff.parse_number("pass"))


def test_html_days_array_keeps_the_unix_time() -> None:
    page = (
        'days: [{"events":[{"dateline":1700000000,"currency":"USD","impactName":"high",'
        '"name":"CPI m/m","actual":"0.4%","forecast":"0.3%","previous":"0.2%"}]}]'
    )
    rows = ff.events_from_html(page)
    assert rows[0]["currency"] == "USD"
    assert rows[0]["impact"] == "high"
    assert rows[0]["time"] == pd.Timestamp(1700000000, unit="s", tz="UTC")


def test_microsecond_bars_use_the_same_clock_as_nanosecond_releases() -> None:
    index = pd.date_range("2024-01-01", periods=8, freq="h", tz="UTC").as_unit("us")
    events = pd.DataFrame(
        {
            "time": [pd.Timestamp("2024-01-01 05:30", tz="UTC")],
            "currency": ["USD"],
            "impact": ["high"],
            "actual": ["0.4%"],
            "forecast": ["0.2%"],
            "previous": ["0.2%"],
        }
    )
    channels = ff.hourly_channels(index, events)
    at = index.get_loc(pd.Timestamp("2024-01-01 05:00", tz="UTC"))
    assert channels[at, 3] == 1.0
    assert channels[:, 0].max() > 0.0


def test_channels_ignore_a_release_until_the_bar_has_closed() -> None:
    index = pd.date_range("2024-01-01", periods=8, freq="h", tz="UTC")
    # Release at 05:30. The bar that opens at 05:00 closes at 06:00, so it may see it.
    # The bar that opens at 04:00 closes at 05:00, before the print.
    events = pd.DataFrame(
        {
            "time": [pd.Timestamp("2024-01-01 05:30", tz="UTC")],
            "currency": ["USD"],
            "impact": ["high"],
            "actual": ["0.4%"],
            "forecast": ["0.2%"],
            "previous": ["0.2%"],
        }
    )
    channels = ff.hourly_channels(index, events)
    before = index.get_loc(pd.Timestamp("2024-01-01 04:00", tz="UTC"))
    at = index.get_loc(pd.Timestamp("2024-01-01 05:00", tz="UTC"))
    assert channels[before, 2] == 0.0
    assert channels[before, 3] == 0.0
    assert channels[at, 3] == 1.0
    assert channels[at, 2] != 0.0
    assert abs(channels[at, 2]) <= 3.0

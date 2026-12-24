"""Forex Factory calendar channels for the hourly close panel.

The historical file is the public Forex Factory snapshot. Weeks after that snapshot
come from CryptoCraft, the Fair Economy calendar that publishes the same release
records (unix time, currency, impact, actual, forecast, previous). forexfactory.com
itself answers HTTP 403 from this machine.

A feature on the bar that opens at t is known when that bar closes, one hour later.
That is the same clock as the return already stored at t. Actuals enter only after
the release. The schedule of a future release is known in advance, so the time until
the next high-impact USD print is allowed.
"""

from __future__ import annotations

import json
import math
from typing import Any

import numpy as np
import pandas as pd

TAU_HOURS = 24.0
CHANNELS = ("usd_high_until", "usd_high_since", "usd_high_surprise", "usd_high_release")
_NANO = {"ns": 1, "us": 1_000, "ms": 1_000_000, "s": 1_000_000_000}


def as_nanos(stamps: pd.DatetimeIndex) -> np.ndarray:
    """Unix nanoseconds. Bar files are microseconds; release clocks are nanoseconds."""
    stamps = pd.DatetimeIndex(pd.to_datetime(stamps, utc=True))
    return stamps.asi8 * _NANO[stamps.unit]


def parse_number(value: object) -> float:
    """Read a calendar print such as ``0.2%`` or ``263K``. Missing stays NaN."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return math.nan
    text = str(value).strip().replace(",", "").lstrip("<>=")
    if text.lower() in {"", "nan", "none", "null"}:
        return math.nan
    mult = 1.0
    suffix = text[-1]
    if suffix in {"K", "k"}:
        mult, text = 1e3, text[:-1]
    elif suffix in {"M", "m"}:
        mult, text = 1e6, text[:-1]
    elif suffix in {"B", "b"}:
        mult, text = 1e9, text[:-1]
    if text.endswith("%"):
        text = text[:-1]
    try:
        return float(text) * mult
    except ValueError:
        return math.nan


def events_from_html(page: str) -> list[dict[str, Any]]:
    """Pull the embedded ``days`` array out of a Fair Economy calendar page."""
    marker = "days: "
    start = page.find(marker)
    if start < 0:
        raise ValueError("calendar page has no days array")
    days, _end = json.JSONDecoder().raw_decode(page[start + len(marker) :])
    rows: list[dict[str, Any]] = []
    for day in days:
        for event in day.get("events", []):
            stamp = event.get("dateline")
            if not isinstance(stamp, (int, float)) or stamp < 1_000_000_000:
                continue
            rows.append(
                {
                    "time": pd.Timestamp(int(stamp), unit="s", tz="UTC"),
                    "currency": str(event.get("currency") or ""),
                    "impact": str(event.get("impactName") or "").lower(),
                    "event": str(event.get("name") or ""),
                    "actual": event.get("actual") or "",
                    "forecast": event.get("forecast") or "",
                    "previous": event.get("previous") or "",
                }
            )
    return rows


def impact_name(label: object) -> str:
    text = str(label or "").lower()
    if "high" in text:
        return "high"
    if "medium" in text or "med" in text:
        return "medium"
    if "low" in text:
        return "low"
    if "holiday" in text:
        return "holiday"
    return "none"


def frame_from_huggingface(path: str) -> pd.DataFrame:
    raw = pd.read_csv(
        path,
        usecols=["DateTime", "Currency", "Impact", "Event", "Actual", "Forecast", "Previous"],
        dtype=str,
    )
    frame = pd.DataFrame(
        {
            "time": pd.to_datetime(raw["DateTime"], utc=True, errors="coerce"),
            "currency": raw["Currency"].fillna(""),
            "impact": raw["Impact"].map(impact_name),
            "event": raw["Event"].fillna(""),
            "actual": raw["Actual"].fillna(""),
            "forecast": raw["Forecast"].fillna(""),
            "previous": raw["Previous"].fillna(""),
            "source": "forexfactory",
        }
    )
    return frame.dropna(subset=["time"])


def hourly_channels(index: pd.DatetimeIndex, events: pd.DataFrame) -> np.ndarray:
    """Four channels, shape ``[len(index), 4]``, aligned to bar opens in ``index``."""
    out = np.zeros((len(index), len(CHANNELS)), dtype=np.float64)
    if events.empty:
        return out
    usd = events[(events["currency"] == "USD") & (events["impact"] == "high")].copy()
    if usd.empty:
        return out
    actual = np.array([parse_number(v) for v in usd["actual"]], dtype=np.float64)
    forecast = np.array([parse_number(v) for v in usd["forecast"]], dtype=np.float64)
    previous = np.array([parse_number(v) for v in usd["previous"]], dtype=np.float64)
    scale = np.fmax(np.fmax(np.abs(forecast), np.abs(previous)), 1e-6)
    surprise = np.clip((actual - forecast) / scale, -3.0, 3.0)
    known = np.isfinite(actual) & np.isfinite(forecast)
    usd["_surprise"] = np.where(known, surprise, 0.0)
    usd["_abs"] = np.abs(usd["_surprise"])
    usd = usd.sort_values(["time", "_abs"])
    event_ns = as_nanos(pd.DatetimeIndex(pd.to_datetime(usd["time"], utc=True)))
    surprise = usd["_surprise"].to_numpy()

    opens = as_nanos(index)
    closes = as_nanos(index + pd.Timedelta(hours=1))
    # pos = number of releases at or before the bar close.
    pos = np.searchsorted(event_ns, closes, side="right")
    last = pos - 1
    nxt = pos
    has_last = last >= 0
    has_next = nxt < len(event_ns)
    hour_ns = 3_600_000_000_000.0
    since = np.full(len(index), np.inf)
    until = np.full(len(index), np.inf)
    since[has_last] = (closes[has_last] - event_ns[last[has_last]]) / hour_ns
    until[has_next] = (event_ns[nxt[has_next]] - closes[has_next]) / hour_ns
    decay = np.exp(-np.minimum(since, 1e6) / TAU_HOURS)
    faded = surprise[np.clip(last, 0, None)] * decay
    out[:, 0] = np.where(has_next, np.exp(-np.minimum(until, 1e6) / TAU_HOURS), 0.0)
    out[:, 1] = np.where(has_last, decay, 0.0)
    out[:, 2] = np.where(has_last, faded, 0.0)
    last_ns = event_ns[np.clip(last, 0, None)]
    released = has_last & (last_ns > opens) & (last_ns <= closes)
    out[:, 3] = released.astype(np.float64)
    return out

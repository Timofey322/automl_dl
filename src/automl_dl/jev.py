"""Client for TypeSafe System One models (Jev) and anonymised states of price series.

Jev answers typed questions (choice, score, noul) about a ``state`` with calibrated
probabilities. A state built here never contains dates, tickers or price levels: a
pretrained model may remember market history, and a backtest is only honest if it
judges the shape of the series, not which period or asset it is looking at.

API: ``POST https://api.typesafe.ai/v1/systemone`` with ``model``, ``state`` and
``questions``; the key goes into ``Authorization: Bearer <key>``.
"""

from __future__ import annotations

import json
import os
import urllib.request
from typing import Any

import numpy as np
from numpy.typing import NDArray

API_URL = "https://api.typesafe.ai/v1/systemone"
MODEL = "jev-latest"

QUESTIONS: dict[str, dict[str, Any]] = {
    "regime": {
        "type": "choice",
        "instructions": (
            "Classify the current regime of the price series described in the state, "
            "judging only the shape of `recent_returns_z` and the summary statistics."
        ),
        "criteria": {
            "uptrend": "Persistent rise with moderate volatility",
            "downtrend": "Persistent decline with moderate volatility",
            "range": "No clear direction, price oscillates around a level",
            "turbulent": "Volatility far above normal, large moves in both directions",
        },
    },
    "anomaly": {
        "type": "noul",
        "instructions": (
            "Does the latest part of the series look like an abnormal event (crash, "
            "spike, or a data error) rather than ordinary market movement?"
        ),
    },
    "continuation": {
        "type": "score",
        "instructions": (
            "How likely is the direction of the last few returns to continue over the "
            "next three observations?"
        ),
        "criteria": ["Likely to reverse", "No edge either way", "Likely to continue"],
    },
}


class JevUnavailableError(RuntimeError):
    """Raised when no API key is configured."""


def window_state(
    close: NDArray[np.float64], vol_span: int = 60, recent: int = 30
) -> dict[str, Any]:
    """Shape-only description of the end of a close series, in volatility units.

    ``close`` must hold at least ``vol_span + recent`` positive prices ending at the
    decision time; nothing after the last element is used.
    """
    close = np.asarray(close, dtype=np.float64)
    if len(close) < vol_span + recent + 1 or (close <= 0).any():
        raise ValueError("need at least vol_span + recent + 1 positive prices")
    ret = np.diff(np.log(close))
    long_vol = float(ret[-vol_span:].std())
    short_vol = float(ret[-recent:].std())
    z = ret[-recent:] / long_vol
    level = np.log(close[-vol_span:])
    peak = level.max()
    trough = level.min()
    x = np.arange(recent)
    slope = np.polyfit(x, np.cumsum(z), 1)[0]

    def move(n: int) -> float:
        return round(
            float((np.log(close[-1]) - np.log(close[-1 - n])) / (long_vol * np.sqrt(n))), 2
        )

    return {
        "recent_returns_z": [round(float(v), 2) for v in z],
        "summary": {
            "move_last_3_z": move(3),
            "move_last_10_z": move(10),
            "move_last_30_z": move(min(30, recent)),
            "drawdown_from_peak_z": round(float((level[-1] - peak) / long_vol), 2),
            "rise_from_trough_z": round(float((level[-1] - trough) / long_vol), 2),
            "volatility_ratio_recent_to_long": round(short_vol / long_vol, 2),
            "share_of_up_moves": round(float((z > 0).mean()), 2),
            "trend_slope_z_per_step": round(float(slope), 3),
        },
        "units": "returns divided by the standard deviation of the last "
        f"{vol_span} returns; no dates, assets or price levels are given",
    }


def request_body(
    state: dict[str, Any] | str, questions: dict[str, dict[str, Any]] | None = None
) -> dict[str, Any]:
    return {"model": MODEL, "state": state, "questions": questions or QUESTIONS}


class JevClient:
    def __init__(self, api_key: str | None = None, timeout: float = 10.0) -> None:
        self.api_key = api_key or os.environ.get("TYPESAFE_API_KEY")
        self.timeout = timeout

    @property
    def available(self) -> bool:
        return bool(self.api_key)

    def ask(
        self, state: dict[str, Any] | str, questions: dict[str, dict[str, Any]] | None = None
    ) -> dict[str, Any]:
        """Answers keyed by question name, as returned by the API."""
        if not self.api_key:
            raise JevUnavailableError("set TYPESAFE_API_KEY to call Jev")
        data = json.dumps(request_body(state, questions)).encode("utf-8")
        req = urllib.request.Request(
            API_URL,
            data=data,
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            payload: dict[str, Any] = json.loads(resp.read().decode("utf-8"))
        answers: dict[str, Any] = payload["answers"]
        return answers

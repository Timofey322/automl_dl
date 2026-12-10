import json

import numpy as np
import pytest

from automl_dl.jev import QUESTIONS, JevClient, JevUnavailableError, request_body, window_state


def prices(n: int = 120, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return 50_000 * np.exp(np.cumsum(rng.normal(0, 0.01, n)))


def test_state_is_scale_free_and_has_no_levels() -> None:
    close = prices()
    state = window_state(close)
    assert state == window_state(close * 37.5)
    numbers = state["recent_returns_z"] + list(state["summary"].values())
    assert max(abs(v) for v in numbers) < 50
    assert "50000" not in json.dumps(state)
    assert len(state["recent_returns_z"]) == 30


def test_state_reflects_trend_direction() -> None:
    up = np.exp(np.linspace(0, 1, 120) + np.random.default_rng(1).normal(0, 0.002, 120))
    state = window_state(up)
    assert state["summary"]["move_last_30_z"] > 0
    assert state["summary"]["drawdown_from_peak_z"] > -3


def test_state_needs_enough_history() -> None:
    with pytest.raises(ValueError):
        window_state(prices(50))


def test_request_body_matches_api_shape() -> None:
    body = request_body({"x": 1})
    assert body["model"] == "jev-latest"
    assert set(body["questions"]) == set(QUESTIONS)
    assert all("type" in q and "instructions" in q for q in body["questions"].values())


def test_client_without_key_refuses(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("TYPESAFE_API_KEY", raising=False)
    client = JevClient()
    assert not client.available
    with pytest.raises(JevUnavailableError):
        client.ask({"x": 1})

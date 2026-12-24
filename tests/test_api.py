import os
from datetime import UTC, datetime, timedelta
from pathlib import Path

import jwt
import pytest
from fastapi.testclient import TestClient

TEST_DB = Path(__file__).resolve().parent / "api_test.db"
os.environ["DATABASE_URL"] = f"sqlite:///{TEST_DB.as_posix()}"
os.environ["JWT_SECRET"] = "test-secret-key-32-bytes-long!!"
os.environ["APP_USERNAME"] = "tester"
os.environ["APP_PASSWORD"] = "test-password"
os.environ["JWT_EXPIRE_MINUTES"] = "30"

from api.db import SessionLocal, engine  # noqa: E402
from api.main import app  # noqa: E402
from api.models import Base  # noqa: E402
from api.service import seed_if_empty  # noqa: E402


@pytest.fixture()
def client():
    if TEST_DB.exists():
        TEST_DB.unlink()
    Base.metadata.drop_all(engine)
    Base.metadata.create_all(engine)
    db = SessionLocal()
    seed_if_empty(db)
    db.close()
    with TestClient(app) as test_client:
        yield test_client
    Base.metadata.drop_all(engine)
    engine.dispose()
    if TEST_DB.exists():
        TEST_DB.unlink()


def auth_header(client: TestClient) -> dict[str, str]:
    response = client.post("/auth/token", json={"username": "tester", "password": "test-password"})
    assert response.status_code == 200
    return {"Authorization": f"Bearer {response.json()['access_token']}"}


def test_info(client: TestClient) -> None:
    response = client.get("/info")
    assert response.status_code == 200
    body = response.json()
    assert body["service"] == "cfd-research-api"
    assert body["docs"] == "/docs"


def test_main_scenario_returns_saved_metrics(client: TestClient) -> None:
    response = client.get("/experiments", params={"model": "har", "limit": 5, "offset": 0})
    assert response.status_code == 200
    rows = response.json()
    assert len(rows) == 1
    assert rows[0]["model"] == "har"
    assert rows[0]["value"] == 0.398


def test_invalid_input_is_422(client: TestClient) -> None:
    response = client.post("/evaluate", json={"widths_bp": [1.0, 2.0]})
    assert response.status_code == 422


def test_protected_route_without_token_is_401(client: TestClient) -> None:
    response = client.delete("/experiments/1")
    assert response.status_code == 401
    assert client.get("/experiments/1").status_code == 200


def test_pages_do_not_overlap(client: TestClient) -> None:
    first = client.get("/experiments", params={"limit": 3, "offset": 0}).json()
    second = client.get("/experiments", params={"limit": 3, "offset": 3}).json()
    ids = [row["id"] for row in first + second]
    assert ids == sorted(ids)
    assert len(ids) == len(set(ids))
    assert client.get("/experiments", params={"model": "missing"}).json() == []
    assert client.get("/experiments", params={"limit": 0}).status_code == 422
    assert client.get("/experiments", params={"offset": -1}).status_code == 422


def test_delete_requires_token_and_then_removes_row(client: TestClient) -> None:
    denied = client.delete("/experiments/1")
    assert denied.status_code == 401
    assert client.get("/experiments/1").json()["id"] == 1
    removed = client.delete("/experiments/1", headers=auth_header(client))
    assert removed.status_code == 204
    assert client.get("/experiments/1").status_code == 404


def test_expired_token_is_401(client: TestClient) -> None:
    token = jwt.encode(
        {"sub": "1", "role": "admin", "exp": datetime.now(UTC) - timedelta(minutes=1)},
        os.environ["JWT_SECRET"],
        algorithm="HS256",
    )
    response = client.get("/me", headers={"Authorization": f"Bearer {token}"})
    assert response.status_code == 401


def test_reader_cannot_delete(client: TestClient) -> None:
    token = jwt.encode(
        {"sub": "1", "role": "reader", "exp": datetime.now(UTC) + timedelta(minutes=5)},
        os.environ["JWT_SECRET"],
        algorithm="HS256",
    )
    response = client.delete("/experiments/1", headers={"Authorization": f"Bearer {token}"})
    assert response.status_code == 403
    assert client.get("/experiments/1").status_code == 200


def test_evaluate_har(client: TestClient) -> None:
    widths = [8 + (i * 3) % 7 + i * 0.05 for i in range(40)]
    response = client.post("/evaluate", json={"widths_bp": widths})
    assert response.status_code == 200
    assert response.json()["forecast_bp"] > 0
    assert response.json()["model"] == "har"


def test_token_contains_user_and_expiry(client: TestClient) -> None:
    response = client.post("/auth/token", json={"username": "tester", "password": "test-password"})
    body = response.json()
    payload = jwt.decode(body["access_token"], os.environ["JWT_SECRET"], algorithms=["HS256"])
    assert payload["sub"] == "1"
    assert payload["exp"] > datetime.now(UTC).timestamp()
    assert body["user_id"] == 1

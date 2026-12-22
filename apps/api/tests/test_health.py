import socket
from collections.abc import Iterator

import pytest
from app.db.engine import get_engine
from app.main import create_app
from fastapi.testclient import TestClient


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    """An API whose database is down: nothing listens on the reserved port."""
    with socket.socket() as reserved:
        reserved.bind(("127.0.0.1", 0))
        port = reserved.getsockname()[1]
        monkeypatch.setenv("RUN_MODE", "local")
        monkeypatch.setenv("API_JWT_SECRET", "x" * 32)
        monkeypatch.setenv("DATABASE_URL", f"postgresql+psycopg://u:hunter2@127.0.0.1:{port}/db")
        get_engine.cache_clear()
        yield TestClient(create_app())
        get_engine.cache_clear()


def test_healthz_works_without_a_database(client: TestClient) -> None:
    response = client.get("/healthz")
    assert (response.status_code, response.json()) == (200, {"status": "ok"})
    assert get_engine.cache_info().currsize == 0  # no database access at all


def test_readyz_fails_when_the_database_is_down(
    client: TestClient, caplog: pytest.LogCaptureFixture
) -> None:
    response = client.get("/readyz")
    assert (response.status_code, response.json()) == (503, {"status": "unavailable"})
    assert "OperationalError" in caplog.text
    assert "hunter2" not in caplog.text


def test_readyz_fails_when_the_database_url_is_missing(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("DATABASE_URL")
    assert client.get("/readyz").status_code == 503

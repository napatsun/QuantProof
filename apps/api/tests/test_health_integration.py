"""Needs a real Postgres: see conftest.py in the root folder."""

from collections.abc import Iterator

import pytest
from app.db.engine import get_engine
from app.main import create_app
from fastapi.testclient import TestClient


@pytest.fixture
def client(server_url: str, monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    monkeypatch.setenv("RUN_MODE", "local")
    monkeypatch.setenv("API_JWT_SECRET", "x" * 32)
    monkeypatch.setenv("DATABASE_URL", server_url)
    get_engine.cache_clear()
    yield TestClient(create_app())
    get_engine().dispose()
    get_engine.cache_clear()


def test_readyz_works_with_a_real_postgres(client: TestClient) -> None:
    response = client.get("/readyz")
    assert (response.status_code, response.json()) == (200, {"status": "ok"})

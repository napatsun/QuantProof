"""Needs a real Postgres. Set TEST_DATABASE_URL to run it, as CI does."""

import os
from collections.abc import Iterator

import pytest
from app.db.engine import get_engine
from app.main import create_app
from fastapi.testclient import TestClient


@pytest.fixture
def database_url() -> str:
    url = os.environ.get("TEST_DATABASE_URL", "")
    if not url:
        reason = "TEST_DATABASE_URL is not set, so there is no test database"
        if os.environ.get("CI"):
            pytest.fail(reason)
        pytest.skip(reason)
    return url


@pytest.fixture
def client(database_url: str, monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    monkeypatch.setenv("RUN_MODE", "local")
    monkeypatch.setenv("API_JWT_SECRET", "x" * 32)
    monkeypatch.setenv("DATABASE_URL", database_url)
    get_engine.cache_clear()
    yield TestClient(create_app())
    get_engine().dispose()
    get_engine.cache_clear()


def test_readyz_works_with_a_real_postgres(client: TestClient) -> None:
    response = client.get("/readyz")
    assert (response.status_code, response.json()) == (200, {"status": "ok"})

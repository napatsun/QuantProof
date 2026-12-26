"""An API on a temporary database that has the demo and made-up "real" rows next to each other."""

from collections.abc import Callable, Iterator
from datetime import date, datetime
from zoneinfo import ZoneInfo

import pytest
from app.auth.access import Caller, current_caller, current_time
from app.db.engine import get_engine
from app.main import create_app
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import Engine

from apps.api.tests.lab import LONG, SESSION
from pipelines.jobs._runs import one_at_a_time
from pipelines.jobs.indicators import calculate_indicators

BANGKOK = ZoneInfo("Asia/Bangkok")
TODAY = date(2026, 4, 1)
NOW = datetime(2026, 4, 1, 12, 0, tzinfo=BANGKOK)  # the last session was on 31 March

# Every name and number is made up. The words of MARKS are in no demo row.
REAL = """
    INSERT INTO universes VALUES ('SP500', 'S&P 500', 'S&P 500');
    INSERT INTO instruments (symbol, name_en, asset_class, market, currency, sector, calendar,
        periods_per_year, sources) VALUES
      ('ZQA', 'Hiddenreal A', 'equity', 'US', 'USD', 'Tech', 'XNYS', 252, '{wikipedia}'),
      ('ZQB', 'Hiddenreal B', 'equity', 'US', 'USD', 'Tech', 'XNYS', 252, '{wikipedia}'),
      ('ZQOLD', 'Hiddenreal Old', 'equity', 'US', 'USD', 'Tech', 'XNYS', 252, '{wikipedia}'),
      ('ZQFUND', 'Hiddenreal Fund', 'etf', 'US', 'USD', NULL, 'XNYS', 252, '{manual}'),
      ('ZQCOIN', 'Hiddenreal Coin', 'crypto', 'CRYPTO', 'USD', NULL, '24/7', 365, '{manual}');
    INSERT INTO universe_members SELECT 'SP500', id, '2020-01-01',
        CASE WHEN symbol = 'ZQOLD' THEN '2026-03-01'::date END
      FROM instruments WHERE market = 'US' AND asset_class = 'equity';
    INSERT INTO prices_daily
      SELECT i.id, d.date, d.close, d.close, d.close, d.close, d.close, 777007701, 'alpaca'
      FROM instruments i, (VALUES ('2025-12-31'::date, 98760.0), ('2026-02-27', 118512.0),
        ('2026-03-24', 120981.0), ('2026-03-30', 122215.5), ('2026-03-31', 123450.0)
      ) AS d(date, close) WHERE i.symbol IN ('ZQA', 'ZQFUND', 'ZQCOIN');
    INSERT INTO fundamentals (instrument_id, as_of, source, debt, debt_to_equity, eps_ttm, notes)
      SELECT id, '2025-12-31', 'sec_edgar', 777007702, 0.7770077003, NULL,
        '{"eps_ttm": {"empty": "PERIODS_DISAGREE"}, "pb": {"empty": "NO_VALUE"}}'
      FROM instruments WHERE symbol = 'ZQA';
    INSERT INTO valuations_latest (instrument_id, as_of, class_market_cap, market_cap,
        dividend_yield, sources, notes)
      SELECT id, '2026-03-31', 777007704, 777007705, 0.07770077006, '{alpaca,sec_edgar}',
        '{"pe_ttm": {"empty": "PERIODS_DISAGREE"}, "dividend_yield": {"warnings": [
          {"code": "DIVIDEND_MISMATCH", "args": {}}]}}'
      FROM instruments WHERE symbol = 'ZQA';
    INSERT INTO data_gaps (instrument_id, kind, gap_start, gap_end, missing_count, source)
      SELECT id, 'dividend', '2025-03-03', '2025-09-01', 1, 'alpaca'
      FROM instruments WHERE symbol = 'ZQA';
    INSERT INTO ingest_runs (job, provider, status, expected, received, data_through, error,
        finished_at) VALUES
      ('prices', 'alpaca', 'succeeded', 777007707, 777007707, '2026-03-31', NULL, now()),
      ('prices', 'alpaca', 'partial', 777007707, 777007706, '2026-03-31', 'HIDDENREAL 1', now()),
      ('demo_build', 'alpaca', 'failed', 777007708, 0, NULL, 'HIDDENREAL 2', now());
"""
MARKS = ("hiddenreal", "zq", "7770077", "123450.0", "alpaca", "sec_edgar", "wikipedia", "sp500")


@pytest.fixture
def mixed_database(demo_database: Engine) -> Engine:
    with demo_database.begin() as connection:
        connection.exec_driver_sql(REAL)
    with one_at_a_time(demo_database) as connection:
        calculate_indicators(connection, TODAY)
    return demo_database


@pytest.fixture
def make_app(monkeypatch: pytest.MonkeyPatch) -> Iterator[Callable[[str], FastAPI]]:
    def make(url: str) -> FastAPI:
        monkeypatch.setenv("RUN_MODE", "local")
        monkeypatch.setenv("API_JWT_SECRET", "x" * 32)
        monkeypatch.setenv("WEB_ORIGIN", "http://127.0.0.1:3000")
        monkeypatch.setenv("DATABASE_URL", url)
        get_engine.cache_clear()
        app = create_app()
        app.dependency_overrides[current_time] = lambda: NOW
        return app

    yield make
    if get_engine.cache_info().currsize:
        get_engine().dispose()
    get_engine.cache_clear()


@pytest.fixture
def demo(mixed_database: Engine, make_app: Callable[[str], FastAPI]) -> TestClient:
    """A visitor."""
    return TestClient(make_app(mixed_database.url.render_as_string(hide_password=False)))


@pytest.fixture
def owner(mixed_database: Engine, make_app: Callable[[str], FastAPI]) -> TestClient:
    """The login comes with issue #25. Until then only a test can be the owner, in this way."""
    app = make_app(mixed_database.url.render_as_string(hide_password=False))
    app.dependency_overrides[current_caller] = lambda: Caller("owner")
    return TestClient(app)


@pytest.fixture
def visitor(demo: TestClient) -> TestClient:
    """A visitor whose browser sends its session."""
    demo.headers["X-Demo-Session"] = SESSION
    return demo


@pytest.fixture
def long_market(mixed_database: Engine) -> Engine:
    """With "real" instruments that have enough days for a backtest."""
    with mixed_database.begin() as connection:
        connection.exec_driver_sql(LONG)
    return mixed_database


@pytest.fixture
def no_database(make_app: Callable[[str], FastAPI]) -> TestClient:
    """Nothing listens on port 1."""
    url = "postgresql+psycopg://hidden-user:hidden-password@127.0.0.1:1/hidden-name"
    return TestClient(make_app(url))

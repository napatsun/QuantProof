"""`qts trial names` with a made-up source. No company and no CUSIP in here is real."""

import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx2 as httpx
import pytest
from sqlalchemy import Engine

from pipelines.cli import main
from pipelines.jobs import cli
from pipelines.jobs._runs import one_at_a_time
from pipelines.jobs.reference import ingest_reference
from pipelines.providers.alpaca import Alpaca
from pipelines.tests.fake_alpaca import KEYS
from pipelines.tests.test_ingest import members, runs, scalars

NOW = datetime(2026, 12, 16, 23, tzinfo=UTC)
CHANGE = {
    "id": "n1",
    "old_symbol": "OLD",
    "new_symbol": "AA",
    "old_cusip": "C-OLD",
    "new_cusip": "C-NEW",
    "process_date": "2024-06-03",
}


def dividend(number: str, symbol: str, cusip: str, day: str) -> dict[str, Any]:
    return {"id": number, "symbol": symbol, "cusip": cusip, "ex_date": day, "rate": 1.2345}


ITEMS = [
    dividend("d1", "OLD", "C-OLD", "2023-03-01"),
    dividend("d2", "OLD", "C-OLD", "2023-06-01"),
    dividend("d3", "OLD", "C-OTHER", "2023-09-01"),  # another company with the old symbol
    dividend("d4", "OLD", "C-LATER", "2025-03-03"),  # after the change
    dividend("d5", "AA", "C-NEW", "2025-06-02"),
]


@pytest.fixture
def source(database: Engine, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> list[Any]:
    with one_at_a_time(database) as connection:
        file = members(tmp_path / "a.csv", "AA,A,Energy,2020-01-01,", "BB,B,Energy,2020-01-01,")
        ingest_reference(connection, file)
    asked: list[Any] = []

    def answer(request: httpx.Request) -> httpx.Response:
        params = dict(request.url.params)
        asked.append(params)
        if params["types"] == "name_change":
            content = {"name_changes": [CHANGE]}
        else:
            field = "symbol" if "symbols" in params else "cusip"
            wanted = params[f"{field}s"].split(",")
            content = {"cash_dividends": [row for row in ITEMS if row[field] in wanted]}
        return httpx.Response(200, json={"corporate_actions": content, "next_page_token": None})

    transport = httpx.MockTransport(answer)
    monkeypatch.setenv("DATABASE_URL", "postgresql://nobody@example.invalid/x")
    monkeypatch.setattr(cli, "get_engine", lambda: database)
    monkeypatch.setattr(
        cli, "_alpaca", lambda: Alpaca(KEYS, transport, lambda: NOW, lambda _: None)
    )
    return asked


def test_it_prints_counts_only_and_stores_nothing(
    database: Engine, source: list[Any], capsys: pytest.CaptureFixture[str]
) -> None:
    before = runs(database)
    assert main(["trial", "names"]) == 0
    shown = capsys.readouterr().out
    assert "the new symbol is one of ours: 1" in shown
    by_new, by_old, by_cusip = shown.split("asked by the ")[1:]
    assert "new symbol: 1 items" in by_new
    assert "old symbol: 4 items" in by_old
    assert "before the change, with the old CUSIP: 2" in by_old
    assert "and of those cash dividends: 2" in by_old
    assert "before the change, with another CUSIP: 1" in by_old
    assert "old CUSIP: 2 items" in by_cusip
    assert not re.search(r"\b(AA|BB|OLD|C-)|\d{4}-\d\d|\d\.\d", shown)
    assert len(source) == 4
    assert not any("symbols" in params and "cusips" in params for params in source)
    assert runs(database) == before
    assert scalars(database, "SELECT count(*) FROM corporate_events") == [0]


def test_without_a_change_nothing_more_is_asked(
    source: list[Any], monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setitem(CHANGE, "new_symbol", "ZZ")
    assert main(["trial", "names"]) == 0
    assert "the new symbol is one of ours: 0" in capsys.readouterr().out
    assert len(source) == 1
    monkeypatch.delitem(CHANGE, "process_date")
    assert main(["trial", "names"]) == 1
    assert "not readable: 1" in capsys.readouterr().out

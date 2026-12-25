"""`qts shares` on a real Postgres. Every value is made up."""

# ruff: noqa: F811 - the fixtures of test_ingest are arguments here

from collections.abc import Callable, Iterator
from datetime import date
from pathlib import Path

import pytest
from sqlalchemy import Engine
from sqlalchemy.exc import DBAPIError

from pipelines.cli import main
from pipelines.jobs import cli
from pipelines.jobs.reference import members_on
from pipelines.tests.test_ingest import (  # noqa: F401 - fixtures
    FUNDAMENTALS,
    Sec,
    approval,
    commands,
    covered,
    members,
    query,
    scalars,
    sec,
    waiting,
)

ROWS = "SELECT decision, decided_by, accession, use_shares, method FROM share_approvals ORDER BY id"

type Typed = Callable[[str], list[str]]


@pytest.fixture
def typed(monkeypatch: pytest.MonkeyPatch) -> Typed:
    """What the owner types. Returns the list of questions."""

    def answer(words: str) -> list[str]:
        questions: list[str] = []

        def ask(question: str) -> str:
            questions.append(question)
            return words

        monkeypatch.setattr("builtins.input", ask)
        return questions

    return answer


@pytest.fixture(autouse=True)
def nobody(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    def ask(_: str) -> str:
        raise EOFError

    monkeypatch.setattr("builtins.input", ask)
    yield


def rows(engine: Engine) -> list[tuple[object, ...]]:
    return [tuple(row) for row in query(engine, ROWS)]


def shares(engine: Engine) -> float | None:
    found: float | None = query(engine, FUNDAMENTALS)[0].shares_outstanding
    return found


def test_nothing_is_stored_before_the_owner_confirms(
    database: Engine, commands: Sec, typed: Typed, capsys: pytest.CaptureFixture[str]
) -> None:
    commands.add("ONE", 1, 120)
    assert main(["ingest", "sec"]) == 0
    approve = ["shares", "approve", "one", "--use", "99", "--reason", "read on page 3"]
    assert main(approve) == 1  # nobody types anything
    for words in ("", "y", "yes", "TWO"):
        typed(words)
        assert main(approve) == 1
    assert rows(database) == []
    capsys.readouterr()
    questions = typed("ONE")
    assert main(approve) == 0
    shown = capsys.readouterr().out
    for part in (
        "cover: 120",
        "average of the quarter: 100",
        "proposed: NOT FOUND",
        "tw.htm",
        "shares: 99 (-1.00% from the average), left out: 21",
        "read on page 3",
    ):
        assert part in shown
    assert len(questions) == 1
    assert rows(database) == [("approved", "owner", "0-26-1", 99, "read on page 3")]
    assert main(["ingest", "sec"]) == 0
    assert (shares(database), waiting(database)) == (99, 0)
    assert main(approve) == 1  # it does not wait any more
    assert "no share count of ONE waits" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("more", "problem"),
    [
        ([], "nothing is proposed"),
        (["--use", "99"], "needs --reason"),
        (["--use", "121", "--reason", "x"], "not more than the cover"),
        (["--use", "0", "--reason", "x"], "more than 0"),
        (["--use", "nan", "--reason", "x"], "more than 0"),
        (["--use", "99", "--reason", "x", "--unvested", "100"], "unvested"),
        (["--use", "120", "--reason", "x", "--other-day", "2025-12-31"], "--other-day"),
    ],
)
def test_wrong_input_is_refused_before_the_question(
    database: Engine,
    commands: Sec,
    typed: Typed,
    capsys: pytest.CaptureFixture[str],
    more: list[str],
    problem: str,
) -> None:
    commands.add("ONE", 1, 120)
    main(["ingest", "sec"])
    questions = typed("ONE")
    assert main(["shares", "approve", "ONE", *more]) == 1
    assert problem in capsys.readouterr().err
    assert (questions, rows(database)) == ([], [])


def test_an_automatic_approval_that_is_taken_back_does_not_return(
    database: Engine, covered: Sec, commands: Sec, typed: Typed, capsys: pytest.CaptureFixture[str]
) -> None:
    covered.names[1]["EntityCommonStockSharesOutstanding"] = 120_000
    assert main(["ingest", "sec"]) == 0
    assert shares(database) == 100_000
    assert main(["shares", "revoke", "ONE"]) == 0
    for _ in range(2):
        assert main(["ingest", "sec"]) == 0
        assert (shares(database), waiting(database)) == (None, 1)
    note = query(database, FUNDAMENTALS)[0].notes["shares_outstanding"]
    assert (note["empty"], note["proposed"]) == ("APPROVAL_REVOKED", 100_000)
    # The same words in the next report approve nothing either.
    covered.cover[1] = ("0-26-2", "2026-09-30")
    assert main(["ingest", "sec"]) == 0
    assert [row[:3] for row in rows(database)] == [
        ("approved", "system", "0-26-1"),
        ("revoked", "owner", "0-26-1"),
    ]
    capsys.readouterr()
    assert main(["shares", "list"]) == 0
    shown = capsys.readouterr().out
    assert "never automatically until you approve one: ONE" in shown
    assert "waiting (1): ONE" in shown
    # The owner approves one, and then the next report can be approved automatically.
    typed("ONE")
    assert main(["shares", "approve", "ONE"]) == 0
    assert main(["ingest", "sec"]) == 0
    assert shares(database) == 100_000
    covered.cover[1] = ("0-26-3", "2026-09-30")
    assert main(["ingest", "sec"]) == 0
    assert rows(database)[-1][:3] == ("approved", "system", "0-26-3")


def test_the_file_never_brings_back_what_was_taken_back(
    database: Engine, commands: Sec, monkeypatch: pytest.MonkeyPatch
) -> None:
    commands.add("ONE", 1, 120)
    other = approval("0-1-1", 9, 9, symbol="NOT.HERE")
    monkeypatch.setattr(cli, "read_approvals", lambda _: [approval("0-26-1", 120, 99), other])
    assert main(["ingest", "sec"]) == 0
    assert shares(database) == 99
    assert main(["shares", "revoke", "ONE", "--reason", "wrong page"]) == 0
    expected = [
        ("approved", "owner", "0-26-1", 99, "x"),
        ("revoked", "owner", "0-26-1", 99, "wrong page"),
    ]
    assert main(["ingest", "sec"]) == 0
    assert (shares(database), rows(database)) == (None, expected)
    # Last, because the real list of members does not have ONE.
    for command in (["ingest", "reference"], ["weekly"]):
        main(command)
        assert rows(database) == expected


def test_the_real_file(database: Engine, commands: Sec, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.undo()
    monkeypatch.setenv("DATABASE_URL", "postgresql://nobody@example.invalid/x")
    monkeypatch.setattr(cli, "get_engine", lambda: database)
    for _ in range(2):
        assert main(["ingest", "reference"]) == 0
        assert len(rows(database)) == 8
    days = scalars(database, "SELECT DISTINCT decided_at::date::text FROM share_approvals")
    assert days == ["2026-12-25"]


def test_nothing_to_take_back(
    database: Engine, commands: Sec, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    assert main(["shares", "revoke", "ONE"]) == 1
    assert "no approval" in capsys.readouterr().err
    assert rows(database) == []


@pytest.mark.parametrize(
    "command",
    [
        "UPDATE share_approvals SET use_shares = 1",
        "DELETE FROM share_approvals",
        "TRUNCATE share_approvals",
        "TRUNCATE instruments CASCADE",
        "INSERT INTO share_approvals (instrument_id, decision, decided_by, accession, "
        "cover_shares, cover_as_of, use_shares, method, url) "
        "SELECT id, 'revoked', 'system', 'a', 1, '2026-01-01', 1, 'x', 'u' FROM instruments",
    ],
)
def test_decisions_are_only_added(
    database: Engine, commands: Sec, command: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(cli, "read_approvals", lambda _: [approval("0-26-1", 120, 99)])
    main(["ingest", "sec"])
    with pytest.raises(DBAPIError), database.begin() as connection:
        connection.exec_driver_sql(command)
    assert len(rows(database)) == 1


def test_the_check_of_all_covers(
    covered: Sec,
    commands: Sec,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """It needs no database, and also reads the covers of counts that are not held."""
    covered.names[1]["EntityCommonStockSharesOutstanding"] = 120_000
    covered.covers[2] = "On October 20, 2026 there were 100 shares outstanding."
    monkeypatch.setattr(cli, "members_on", lambda *_: ["ONE", "TWO"])
    monkeypatch.setattr(cli, "get_engine", None)
    monkeypatch.delenv("DATABASE_URL")
    assert main(["shares", "check"]) == 0
    shown = capsys.readouterr().out
    assert "says how many shares to leave out: 1" in shown
    assert "leaves nothing out: 1" in shown
    assert "ONE: 120,000 - 20,000" in shown
    assert "without any earlier decision: 1" in shown
    del covered.covers[2]
    (text,) = (tmp_path / "cache").glob("text-2-*")
    text.unlink()
    assert main(["shares", "check"]) == 3
    assert "could not be read now: 1" in capsys.readouterr().out
    assert main(["shares", "check", "--cache", str(tmp_path / "none")]) == 1
    monkeypatch.setenv("SEC_CONTACT_EMAIL", "")
    assert main(["shares", "check"]) == 1


def test_the_members_of_a_day(tmp_path: Path) -> None:
    file = members(
        tmp_path / "a.csv", "AA,A,Energy,2020-01-01,", "BB,B,Energy,2020-01-01,2026-03-01"
    )
    assert members_on(file, date(2026, 3, 1)) == ["AA", "BB"]
    assert members_on(file, date(2026, 3, 2)) == ["AA"]
    assert members_on(file, date(2019, 3, 2)) == []

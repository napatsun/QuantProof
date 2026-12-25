"""The ingest jobs on a real Postgres. Every value is made up and nothing uses the network."""

import json
from collections.abc import Callable
from datetime import date
from pathlib import Path
from typing import Any

import pytest
from sqlalchemy import Engine, text

from pipelines.cli import main
from pipelines.jobs import cli
from pipelines.jobs._runs import JobError, one_at_a_time, recorded
from pipelines.jobs.official import ingest_fx, ingest_rates
from pipelines.jobs.reference import ingest_reference
from pipelines.jobs.sec import Outcome, count_waiting, ingest_sec, report
from pipelines.providers import usdthb
from pipelines.providers._http import SourceError
from pipelines.providers.sec_edgar import Files, ReferenceFileError, SecEdgar, read_reference
from pipelines.providers.sec_edgar import _client as client
from pipelines.tests.test_official_sources import ecb, fed, treasury

TODAY = date(2026, 12, 25)
EMAIL = "tester@example.invalid"


def query(engine: Engine, command: str) -> list[Any]:
    with engine.connect() as connection:
        return list(connection.execute(text(command)).all())


def scalars(engine: Engine, command: str) -> list[Any]:
    return [row[0] for row in query(engine, command)]


def runs(engine: Engine) -> list[tuple[Any, ...]]:
    command = "SELECT job, provider, status, expected, received, error FROM ingest_runs ORDER BY id"
    return [tuple(row) for row in query(engine, command)]


# --- runs


def test_only_one_ingest_at_a_time(database: Engine) -> None:
    with (
        one_at_a_time(database),
        pytest.raises(JobError, match="another ingest"),
        one_at_a_time(database),
    ):
        pass
    with one_at_a_time(database):  # the lock is free again
        pass


def test_a_failure_saves_no_row_and_no_value_in_the_error(database: Engine) -> None:
    with one_at_a_time(database) as connection:
        with (
            pytest.raises(RuntimeError),
            recorded(connection, "x", "y"),
        ):
            connection.exec_driver_sql("INSERT INTO universes VALUES ('A', 'a', 'a')")
            raise RuntimeError(EMAIL)
        with recorded(connection, "x", "y") as run:
            run.received = 3
    assert scalars(database, "SELECT code FROM universes") == []
    (first, second) = runs(database)
    assert first[2] == "failed"
    assert EMAIL not in first[5]
    assert second == ("x", "y", "succeeded", None, 3, None)
    assert scalars(database, "SELECT count(*) FROM ingest_runs WHERE finished_at IS NULL") == [0]


def test_a_killed_run_is_closed_by_the_next_one(database: Engine) -> None:
    with database.begin() as connection:
        connection.exec_driver_sql(
            "INSERT INTO ingest_runs (job, provider, status, is_demo) VALUES "
            "('x', 'y', 'running', false), ('x', 'y', 'running', true), "
            "('z', 'y', 'running', false)"
        )
    with one_at_a_time(database) as connection, recorded(connection, "x", "y"):
        pass
    states = scalars(database, "SELECT status FROM ingest_runs ORDER BY id")
    assert states == ["failed", "running", "running", "succeeded"]


# --- reference

HEADER = "symbol,name,sector,valid_from,valid_to,source,checked_at"


def members(path: Path, *rows: str) -> Path:
    path.write_text("\n".join([HEADER, *(f"{row},x,2026-12-22" for row in rows)]) + "\n")
    return path


def add_members(engine: Engine, path: Path) -> None:
    with one_at_a_time(engine) as connection:
        ingest_reference(connection, path)


def test_the_universe_follows_the_file(database: Engine, tmp_path: Path) -> None:
    file = members(tmp_path / "a.csv", "TW,Two,Energy,2020-01-01,", "ON,One,Energy,2020-01-01,")
    add_members(database, file)
    ids = query(database, "SELECT symbol, id FROM instruments ORDER BY symbol")
    with database.begin() as connection:
        connection.exec_driver_sql("""UPDATE instruments SET provider_ids = '{"sec_edgar": "7"}'""")
    # One left, one was renamed, and one start date was wrong.
    file = members(
        tmp_path / "a.csv", *("TW,New,Energy,2019-01-01,", "ON,One,Energy,2020-01-01,2026-12-01")
    )
    for _ in range(2):
        add_members(database, file)
    assert query(database, "SELECT symbol, id FROM instruments ORDER BY symbol") == ids
    assert scalars(database, "SELECT name_en FROM instruments ORDER BY symbol") == ["One", "New"]
    assert scalars(database, "SELECT provider_ids ->> 'sec_edgar' FROM instruments") == ["7", "7"]
    found = query(
        database,
        "SELECT symbol, valid_from::text, valid_to::text FROM universe_members "
        "JOIN instruments ON id = instrument_id ORDER BY symbol",
    )
    assert [tuple(row) for row in found] == [
        ("ON", "2020-01-01", "2026-12-01"),
        ("TW", "2019-01-01", None),
    ]


def test_the_real_file_twice(database: Engine) -> None:
    count = "SELECT count(*), count(*) FILTER (WHERE valid_to IS NULL) FROM universe_members"
    for _ in range(2):
        add_members(database, cli.REFERENCE / "sp500.csv")
        assert tuple(query(database, count)[0]) == (505, 503)


@pytest.mark.parametrize(
    "row", ["TW,Two,,2020-01-01,", "TW,Two,Energy,,", "TW,Two,Energy,2020-01-02,2020-01-01"]
)
def test_a_wrong_reference_row_changes_nothing(database: Engine, tmp_path: Path, row: str) -> None:
    add_members(database, members(tmp_path / "a.csv", "ON,One,Energy,2020-01-01,"))
    with pytest.raises(JobError, match="the row of TW"):
        add_members(database, members(tmp_path / "a.csv", row))
    assert scalars(database, "SELECT symbol FROM instruments") == ["ON"]
    assert runs(database)[-1][2] == "failed"


# --- UST13W and USDTHB


def test_rates_start_with_all_years_and_go_on_from_the_last_day(database: Engine) -> None:
    asked: list[str] = []

    def get(url: str) -> bytes:
        year = url[-4:]
        asked.append(year)
        return treasury((f"{year}-01-03", "4.2"), (f"{year}-12-20", "4.0"))

    with one_at_a_time(database) as connection:
        run = ingest_rates(connection, get, TODAY)
        assert (run.status, run.received, run.data_through) == ("succeeded", 50, date(2026, 12, 20))
        assert asked == [str(year) for year in range(2002, 2027)]
        asked.clear()
        before = query(database, "SELECT * FROM rates_daily ORDER BY date")
        ingest_rates(connection, get, TODAY)
    assert asked == ["2026"]
    assert query(database, "SELECT * FROM rates_daily ORDER BY date") == before
    assert set(scalars(database, "SELECT series || ' ' || source FROM rates_daily")) == {
        "UST13W us_treasury"
    }


def test_rates_that_stop_halfway_are_partial_and_go_on(database: Engine) -> None:
    def get(url: str) -> bytes:
        if url.endswith("2010"):
            raise SourceError("status 429")
        return treasury((f"{url[-4:]}-06-01", "1"))

    with one_at_a_time(database) as connection:
        run = ingest_rates(connection, get, TODAY)
        assert (run.status, run.received, run.error) == ("partial", 8, "2010: status 429")
        ingest_rates(connection, lambda u: treasury((f"{u[-4:]}-06-01", "1")), TODAY)
    assert scalars(database, "SELECT count(*) FROM rates_daily") == [25]
    assert [run[2] for run in runs(database)] == ["partial", "succeeded"]


@pytest.mark.parametrize("ecb_first", [True, False])
def test_the_fed_only_fills_the_days_that_the_ecb_does_not_have(
    database: Engine, ecb_first: bool
) -> None:
    answers = {
        usdthb.ECB_URL: ecb(("2026-01-05", "1", "32"), ("2026-01-06", "1", "33")),
        usdthb.FED_URL: fed(("5-JAN-26", "31"), ("7-JAN-26", "34")),
    }
    order = [usdthb.ECB, usdthb.FED]
    with one_at_a_time(database) as connection:
        for source in (order if ecb_first else order[::-1]) * 2:
            ingest_fx(connection, answers.__getitem__, source)
    rows = query(database, "SELECT date::text, rate, source FROM fx_daily ORDER BY date")
    assert [tuple(row) for row in rows] == [
        ("2026-01-05", 32, "ecb"),
        ("2026-01-06", 33, "ecb"),
        ("2026-01-07", 34, "fed"),
    ]


def test_a_source_that_fails_keeps_the_old_days(database: Engine) -> None:
    def broken(_: str) -> bytes:
        raise SourceError("status 500")

    with one_at_a_time(database) as connection:
        ingest_fx(connection, lambda _: ecb(("2026-01-05", "1", "32")), usdthb.ECB)
        ingest_rates(connection, lambda _: treasury(("2026-01-05", "4")), TODAY)
        with pytest.raises(SourceError):
            ingest_fx(connection, broken, usdthb.ECB)
        assert ingest_rates(connection, broken, TODAY).status == "failed"
    assert scalars(database, "SELECT rate FROM fx_daily") == [32]
    assert scalars(database, "SELECT value FROM rates_daily") == [0.04]
    assert [run[2] for run in runs(database)] == ["succeeded", "succeeded", "failed", "failed"]


# --- company reports


class Sec:
    """A made-up SEC with a few companies. Each has one 10-K, of its last year."""

    def __init__(self) -> None:
        self.names: dict[int, dict[str, float]] = {}
        self.symbols: dict[str, int] = {}
        self.cover: dict[int, tuple[str, str]] = {}
        self.broken: dict[int, Exception] = {}
        self.asked: list[str] = []
        self.days = {"EntityCommonStockSharesOutstanding": "2026-10-20"}

    def add(self, symbol: str, cik: int, cover: float = 100, **names: float) -> None:
        self.symbols[symbol] = cik
        self.cover[cik] = ("0-26-1", "2026-09-30")
        self.names[cik] = {
            "EntityCommonStockSharesOutstanding": cover,
            "WeightedAverageNumberOfSharesOutstandingBasic": 100,
            "EarningsPerShareDiluted": 2,
            "StockholdersEquity": 1000,
            "NetIncomeLoss": 200,
            "LongTermDebt": 500,
            "ShortTermBorrowings": 0,
            **names,
        }

    def __call__(self, url: str) -> bytes:
        self.asked.append(url)
        if url == client.TICKERS:
            listed = [{"ticker": s, "cik_str": c} for s, c in self.symbols.items()]
            return json.dumps(dict(enumerate(listed))).encode()
        cik = next(c for c in self.names if f"CIK{c:010d}" in url or f"/data/{c}/" in url)
        if cik in self.broken:
            raise self.broken[cik]
        number, end = self.cover[cik]
        if "submissions" in url:
            recent = {
                "form": ["10-K"],
                "filingDate": ["2026-10-30"],
                "reportDate": [end],
                "accessionNumber": [number],
                "primaryDocument": ["tw.htm"],
            }
            return json.dumps({"filings": {"recent": recent}}).encode()
        if "companyfacts" not in url:
            raise client.NotFoundError("status 404")
        groups: dict[str, Any] = {"us-gaap": {}, "dei": {}}
        for name, value in self.names[cik].items():
            fact = {"end": self.days.get(name, end), "val": value, "accn": number}
            fact |= {"filed": "2026-10-30", "form": "10-K"}
            if name.startswith(("Weighted", "Earnings", "NetIncome", "PreferredStockDividends")):
                fact["start"] = "2025-10-01"
            unit = "USD/shares" if "PerShare" in name else "shares" if "Shares" in name else "USD"
            group = "dei" if name.startswith("Entity") else "us-gaap"
            groups[group][name] = {"units": {unit: [fact]}}
        return json.dumps({"facts": groups}).encode()


@pytest.fixture
def sec(database: Engine, tmp_path: Path) -> Sec:
    """Three members of the index: TWO and TWO.B are one company."""
    rows = [f"{symbol},Name,Energy,2020-01-01," for symbol in ("ONE", "TWO", "TWO.B")]
    add_members(database, members(tmp_path / "members.csv", *rows))
    found = Sec()
    found.add("ONE", 1)
    found.add("TWO", 2)
    found.symbols["TWO-B"] = 2  # the spelling of the SEC
    return found


@pytest.fixture
def ingest(database: Engine, sec: Sec, tmp_path: Path) -> Callable[..., Outcome]:
    def run(*approvals: dict[str, str]) -> Outcome:
        files = Files(sec, tmp_path / "cache", max_age=0)
        with one_at_a_time(database) as connection:
            return ingest_sec(connection, SecEdgar(files, [], list(approvals)), TODAY)

    return run


FUNDAMENTALS = (
    "SELECT i.symbol, f.* FROM fundamentals f JOIN instruments i ON i.id = f.instrument_id "
    "ORDER BY symbol, as_of"
)


def test_the_columns_of_a_report(
    database: Engine, sec: Sec, ingest: Callable[..., Outcome]
) -> None:
    sec.add("ONE", 1, 103, PreferredStockValue=200, PreferredStockDividendsIncomeStatementImpact=20)
    outcome = ingest()
    assert (outcome.run.status, outcome.run.expected, outcome.run.received) == ("succeeded", 3, 3)
    row, *_ = query(database, FUNDAMENTALS)
    assert (row.as_of, row.filed_at) == (date(2026, 9, 30), date(2026, 10, 30))
    assert (row.shares_as_of, row.accession) == (date(2026, 10, 20), "0-26-1")
    assert (row.source, row.shares_outstanding, row.class_shares) == ("sec_edgar", 103, 103)
    assert (row.equity, row.common_equity, row.debt) == (1000, 800, 500)
    assert (row.eps_ttm, row.common_income_ttm) == (2, 180)
    assert (row.roe, row.debt_to_equity) == (180 / 800, 0.5)
    always = {"warnings": [{"code": "DEBT_MAY_BE_INCOMPLETE", "args": {}}]}
    assert row.notes == {"debt": always, "debt_to_equity": always}
    ciks = scalars(database, "SELECT provider_ids ->> 'sec_edgar' FROM instruments ORDER BY symbol")
    assert ciks == ["0000000001", "0000000002", "0000000002"]


def test_a_second_run_changes_no_row(
    database: Engine, sec: Sec, ingest: Callable[..., Outcome]
) -> None:
    ingest()
    before = query(database, FUNDAMENTALS)
    versions = scalars(database, "SELECT xmin::text FROM fundamentals ORDER BY instrument_id")
    ingest()
    assert query(database, FUNDAMENTALS) == before
    after = scalars(database, "SELECT xmin::text FROM fundamentals ORDER BY instrument_id")
    assert after == versions  # not even written again
    sec.cover[1] = ("0-26-2", "2026-12-20")  # a new report is a new row
    ingest()
    assert scalars(database, "SELECT count(*) FROM fundamentals") == [4]


def test_an_empty_value_has_its_reason_everywhere(
    database: Engine, sec: Sec, ingest: Callable[..., Outcome]
) -> None:
    sec.add("ONE", 1, StockholdersEquity=-5)
    del sec.names[2]["LongTermDebt"], sec.names[2]["EarningsPerShareDiluted"]
    del sec.names[2]["ShortTermBorrowings"]
    ingest()
    one, two, _ = query(database, FUNDAMENTALS)
    assert (one.equity, one.roe, one.debt_to_equity) == (-5, None, None)
    for name in ("roe", "debt_to_equity", "pb"):
        assert one.notes[name] == {"empty": "EQUITY_NOT_POSITIVE"}
    assert (two.debt, two.eps_ttm) == (None, None)  # not 0
    assert two.notes["debt"] == two.notes["debt_to_equity"] == {"empty": "NOT_FOUND"}
    assert two.notes["eps_ttm"] == {"empty": "NO_EPS"}


def test_the_warning_about_other_owners_goes_to_every_ratio(
    database: Engine, sec: Sec, ingest: Callable[..., Outcome]
) -> None:
    del sec.names[1]["StockholdersEquity"]
    total = "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest"
    sec.names[1][total] = 1000
    ingest()
    row, *_ = query(database, FUNDAMENTALS)
    for name in ("equity", "common_equity", "pb", "roe", "debt_to_equity"):
        codes = [warning["code"] for warning in row.notes[name]["warnings"]]
        assert "NONCONTROLLING_MAY_BE_INCLUDED" in codes, name


def approval(accession: str, cover: str, use: str, **more: str) -> dict[str, str]:
    row = {"symbol": "ONE", "accession": accession, "cover_shares": cover, "use_shares": use}
    rest = {"ratios": "ok", "unvested_shares": "", "other_day": "", "reason": "x"}
    return {**row, **rest, "approved_at": "2026-10-30", **more}


def test_a_held_count_waits_and_the_other_values_stay(
    database: Engine, sec: Sec, ingest: Callable[..., Outcome]
) -> None:
    sec.add("ONE", 1, 120, TreasuryStockCommonShares=21)
    old = approval("0-25-9", "118", "98")
    outcome = ingest(old)
    row, *_ = query(database, FUNDAMENTALS)
    assert (row.shares_outstanding, row.class_shares) == (None, None)
    assert (row.eps_ttm, row.roe, row.debt_to_equity) == (2, 0.2, 0.5)
    note = row.notes["shares_outstanding"]
    assert (note["empty"], note["cover"], note["average"]) == ("APPROVAL_EXPIRED", 120, 100)
    assert note["last_approved"]["shares"] == 98  # to look at, never used
    assert row.notes["pb"] == {"empty": "APPROVAL_EXPIRED"}
    with database.connect() as connection:
        assert count_waiting(connection, TODAY) == 1

    lines: list[str] = []
    report(outcome, lines.append)
    shown = "\n".join(lines)
    assert "cover: 120 (+20.0% from the average 100)" in shown
    # The treasury shares are of the balance sheet, not of the day of the cover.
    assert "proposed: NOT FOUND" in shown
    assert "98" not in shown
    assert "https://www.sec.gov/Archives/edgar/data/1/0261/tw.htm" in shown

    assert not ingest(old, approval("0-26-1", "120", "99")).drafts
    row, *_ = query(database, FUNDAMENTALS)
    assert row.shares_outstanding == 99
    with database.connect() as connection:
        assert count_waiting(connection, TODAY) == 0


def test_a_draft_row_is_refused_until_it_is_complete(
    sec: Sec, ingest: Callable[..., Outcome], tmp_path: Path
) -> None:
    sec.add("ONE", 1, 120)
    (draft,) = ingest(approval("0-25-9", "118", "118")).drafts
    assert draft.proposed == 120
    source = cli.REFERENCE / "sec_share_approvals.csv"
    header, *rows = source.read_text(encoding="utf-8").splitlines()
    names = ("sec_share_classes.csv", "sec_share_approvals.csv")
    (tmp_path / names[0]).write_bytes((cli.REFERENCE / names[0]).read_bytes())
    file = tmp_path / names[1]
    file.write_text("\n".join([header, *rows, draft.csv()]), encoding="utf-8")
    with pytest.raises(ReferenceFileError, match="the row of ONE"):
        read_reference(tmp_path)
    assert len(draft.csv().split(",")) == len(header.split(","))
    file.write_text("\n".join([header, *rows]), encoding="utf-8")
    assert len(read_reference(tmp_path)[1]) == len(rows)


def test_the_same_day_treasury_shares_are_proposed(
    sec: Sec, ingest: Callable[..., Outcome]
) -> None:
    sec.add("ONE", 1, 120, TreasuryStockCommonShares=19)
    sec.days["TreasuryStockCommonShares"] = "2026-10-20"
    (draft,) = ingest(approval("0-25-9", "118", "98")).drafts
    assert draft.proposed == 101
    assert "on the same day" in draft.method


@pytest.mark.parametrize("status", [403, 429])
def test_a_refusal_keeps_what_was_there_and_is_not_done(
    database: Engine, sec: Sec, ingest: Callable[..., Outcome], status: int
) -> None:
    ingest()
    sec.names[1]["StockholdersEquity"] = 1100
    sec.names[2]["StockholdersEquity"] = 9999
    sec.broken[2] = client.RefusedError(f"status {status} from the SEC. Wait 10 minutes.")
    outcome = ingest()
    assert outcome.run.status == "partial"
    assert (outcome.run.expected, outcome.run.received) == (3, 1)
    assert outcome.unread == {"TWO": "not asked", "TWO.B": "not asked"}
    assert scalars(database, f"SELECT equity FROM ({FUNDAMENTALS}) x") == [1100, 1000, 1000]
    assert f"status {status}" in runs(database)[-1][5]
    sec.broken.clear()
    assert ingest().run.status == "succeeded"  # the next run reads all of them again
    assert scalars(database, f"SELECT equity FROM ({FUNDAMENTALS}) x") == [1100, 9999, 9999]


def test_when_nothing_was_read_the_run_failed(
    database: Engine, sec: Sec, ingest: Callable[..., Outcome]
) -> None:
    ingest()
    sec.broken = {1: client.FetchError("timeout"), 2: client.FetchError("timeout")}
    assert ingest().run.status == "failed"
    assert scalars(database, "SELECT count(*) FROM fundamentals") == [3]


def test_unexpected_data_is_one_unread_company(sec: Sec, ingest: Callable[..., Outcome]) -> None:
    sec.cover[1] = ("0-26-1", "not a day")
    outcome = ingest()
    assert outcome.unread == {"ONE": "unexpected data (ValueError)"}
    assert outcome.run.received == 2


def test_a_symbol_that_left_the_list_keeps_its_cik(
    sec: Sec, ingest: Callable[..., Outcome]
) -> None:
    ingest()
    del sec.symbols["ONE"]
    assert ingest().run.status == "succeeded"
    sec.add("ONE", 3)  # a new holding company
    assert ingest().moved == ["ONE"]


def test_sec_needs_members(database: Engine, tmp_path: Path) -> None:
    provider = SecEdgar(Files(Sec(), tmp_path), [], [])
    with one_at_a_time(database) as connection, pytest.raises(JobError, match="ingest reference"):
        ingest_sec(connection, provider, TODAY)


# --- commands


@pytest.fixture
def commands(database: Engine, sec: Sec, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Sec:
    """`qts` with the made-up sources."""
    monkeypatch.setenv("DATABASE_URL", "postgresql://nobody@example.invalid/x")
    monkeypatch.setenv("SEC_CONTACT_EMAIL", EMAIL)
    monkeypatch.setattr(cli, "get_engine", lambda: database)
    monkeypatch.setattr(cli, "make_fetch", lambda _: sec)
    monkeypatch.setattr(cli, "Files", lambda f, _: Files(f, tmp_path / "cache", max_age=0))
    monkeypatch.setattr(cli, "read_reference", lambda _: ([], []))
    monkeypatch.setattr(cli, "_today", lambda: TODAY)
    return sec


LAST_LINE = "share counts that wait for your approval: "


def last_line(capsys: pytest.CaptureFixture[str]) -> str:
    captured = capsys.readouterr()
    assert EMAIL not in captured.out + captured.err
    assert "Traceback" not in captured.err
    return captured.out.splitlines()[-1]


def test_the_number_of_waiting_counts_is_always_last(
    commands: Sec, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["ingest", "sec"]) == 0
    assert last_line(capsys) == f"{LAST_LINE}0"
    commands.add("ONE", 1, 120)
    assert main(["ingest", "sec"]) == 0
    assert last_line(capsys) == f"{LAST_LINE}1"


def test_a_partial_run_names_the_companies_and_is_not_zero(
    commands: Sec, capsys: pytest.CaptureFixture[str]
) -> None:
    commands.broken[2] = client.RefusedError("status 429 from the SEC.")
    assert main(["ingest", "sec"]) == 3
    shown = capsys.readouterr().out
    assert "not asked: TWO TWO.B" in shown
    assert "sec: PARTIAL: 1 of 3 read" in shown
    assert shown.splitlines()[-1] == f"{LAST_LINE}0"
    commands.broken[1] = client.FetchError("timeout")
    assert main(["ingest", "sec"]) == 1


def test_without_an_email(
    commands: Sec, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("SEC_CONTACT_EMAIL", " ")
    assert main(["ingest", "sec"]) == 1
    assert last_line(capsys) == f"{LAST_LINE}0"
    assert main(["weekly"]) == 0
    assert "SKIPPED" in capsys.readouterr().out
    assert commands.asked == []


def test_weekly_goes_on_after_a_failure(
    commands: Sec, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, database: Engine
) -> None:
    monkeypatch.setattr(cli, "REFERENCE", tmp_path)
    (tmp_path / "sp500.csv").write_text(HEADER + "\n")
    assert main(["weekly"]) == 1
    assert [run[:3] for run in runs(database)[-3:]] == [
        ("reference", "wikipedia", "failed"),
        ("reference", "manual", "failed"),
        ("sec", "sec_edgar", "succeeded"),
    ]


def test_the_public_sources(
    commands: Sec, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def get(url: str) -> bytes:
        if url == usdthb.ECB_URL:
            raise SourceError("status 500")
        return fed(("5-JAN-26", "31")) if url == usdthb.FED_URL else treasury(("2026-01-05", "4"))

    monkeypatch.setattr(cli, "make_get", lambda: get)
    assert main(["ingest", "rates"]) == 0
    assert main(["ingest", "fx"]) == 1  # and the other source is still saved
    shown = capsys.readouterr().out
    assert "fx ecb: FAILED: status 500" in shown
    assert "fx fed: SUCCEEDED: 1 read up to 2026-01-05" in shown


def test_no_database(
    commands: Sec, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.delenv("DATABASE_URL")
    assert main(["ingest", "rates"]) == 1
    assert "DATABASE_URL is not set" in capsys.readouterr().err

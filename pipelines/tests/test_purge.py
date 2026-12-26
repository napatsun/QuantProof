"""`qts purge` on a real Postgres and in a temporary folder. Every value is made up."""

import json
import os
import re
from collections.abc import Callable
from pathlib import Path

import pytest
from sqlalchemy import Engine, create_engine, text

from pipelines.cli import main
from pipelines.jobs import cli, purge, trial

ROWS = """
    INSERT INTO instruments (symbol, name_en, asset_class, market, currency, calendar)
      VALUES ('AA', 'A', 'equity', 'US', 'USD', 'XNYS'), ('BB', 'B', 'equity', 'US', 'USD', 'XNYS'),
             ('CC', 'C', 'equity', 'US', 'USD', 'XNYS'), ('EE', 'E', 'equity', 'US', 'USD', 'XNYS');
    CREATE TEMP TABLE one AS SELECT symbol, id, s.source, s.sources FROM instruments JOIN (VALUES
      ('AA', 'alpaca', '{sec_edgar,alpaca}'::text[]), ('BB', 'finnhub', '{finnhub}'),
      ('CC', 'sec_edgar', '{sec_edgar}'), ('EE', 'manual', '{}')
      ) s(symbol, source, sources) USING (symbol) WHERE market = 'US';
    INSERT INTO prices_daily SELECT id, '2026-03-02', 1, 1, 1, 1, 1, 1, source, 0 FROM one;
    INSERT INTO quotes_latest (instrument_id, price, quoted_at, freshness, source)
      SELECT id, 1, now(), 'x', source FROM one;
    INSERT INTO corporate_events (instrument_id, type, event_date, amount, source)
      SELECT id, 'split', '2026-03-02', 2, source FROM one;
    INSERT INTO data_gaps (instrument_id, kind, gap_start, gap_end, missing_count, source)
      SELECT id, kind, '2026-03-02', '2026-03-02', 1, source FROM one,
      (VALUES ('price'), ('dividend')) k(kind);
    INSERT INTO fundamentals (instrument_id, as_of, source)
      SELECT id, '2026-03-02', source FROM one;
    INSERT INTO news_items (url, title, publisher, published_at, source)
      SELECT 'https://example.com/' || symbol, 'x', 'x', now(), source FROM one;
    INSERT INTO indicators_latest (instrument_id, as_of, sources)
      SELECT id, '2026-03-02', sources FROM one;
    INSERT INTO valuations_latest (instrument_id, as_of, sources)
      SELECT id, '2026-03-02', sources FROM one;
    INSERT INTO sentiment_daily (kind, date, score, sources)
      SELECT symbol, '2026-03-02', 1, sources FROM one;
    INSERT INTO universes VALUES ('SP500', 'x', 'x');
    INSERT INTO universe_members SELECT 'SP500', id, '2020-01-01' FROM one;
    INSERT INTO pair_scans (scan_date, universe_code, y_id, x_id, sources, n_pairs_tested,
                            code_version, data_hash)
      SELECT '2026-03-02', 'SP500', id, id, sources, 1, 'c', 'd' FROM one;
    INSERT INTO rates_daily VALUES ('UST13W', '2026-03-02', 0.01, 'us_treasury')
      ON CONFLICT DO NOTHING;
    INSERT INTO share_approvals (instrument_id, decision, decided_by, accession, cover_shares,
                                 cover_as_of, use_shares, method, url)
      SELECT id, 'approved', 'owner', '0-26-1', 2, '2026-03-02', 1, 'x', 'u' FROM one;
    INSERT INTO users (github_id, role) VALUES (1, 'owner');
    INSERT INTO watchlists (user_id, name) SELECT id, 'x' FROM users;
    INSERT INTO watchlist_items (watchlist_id, instrument_id)
      SELECT w.id, one.id FROM watchlists w, one;
    INSERT INTO portfolios (user_id, name) SELECT id, 'x' FROM users;
    INSERT INTO holdings SELECT p.id, one.id, 1, 1 FROM portfolios p, one;
    INSERT INTO alerts (user_id, instrument_id, type, params)
      SELECT u.id, one.id, 'x', '{}' FROM users u, one;
    INSERT INTO alert_events (alert_id, bar_date, snapshot, sources)
      SELECT a.id, '2026-03-02', '{}', one.sources
      FROM alerts a JOIN one ON one.id = a.instrument_id;
    INSERT INTO strategy_families (name, hypothesis) VALUES ('real', 'h');
    INSERT INTO backtest_runs (family_id, strategy, instrument_ids, params, config, seed,
                               code_version, data_hash, metrics, equity, sources)
      SELECT f.id, one.symbol, ARRAY[one.id], '{}', '{}', 1, 'c', 'd', '{"sharpe": 1}',
             '[1]', sources
      FROM strategy_families f, one WHERE f.name = 'real';
    INSERT INTO trials (family_id, run_id, config, config_hash, data_hash, code_version, n_obs)
      SELECT family_id, r.id, '{}', strategy, 'd', 'c', 10 FROM backtest_runs r
      JOIN one ON one.symbol = r.strategy;
    INSERT INTO audit_reports (run_id, verdict, gates, config, n_trials, seed, code_version,
                               data_hash)
      SELECT r.id, 'FRAGILE', '{}', '{}', 4, 1, 'c', 'd' FROM backtest_runs r
      JOIN one ON one.symbol = r.strategy;
    INSERT INTO forward_tracks (run_id) SELECT r.id FROM backtest_runs r
      JOIN one ON one.symbol = r.strategy;
    INSERT INTO forward_signals (run_id, signal_date, target_weights, code_version, data_hash)
      SELECT run_id, '2026-03-02', '{}', 'c', 'd' FROM forward_tracks;
    INSERT INTO jobs (kind, scope, status, request, result, sources)
      SELECT symbol, 'owner', 'succeeded', '{"n": 1}', '{"x": 1}', sources FROM one;
    INSERT INTO jobs (kind, scope, status, request, result)
      VALUES ('visitor', 'demo', 'succeeded', '{}', '{"x": 1}');
    INSERT INTO ingest_runs (job, provider, status) VALUES ('prices', 'alpaca', 'succeeded');
"""

type Purge = Callable[..., int]
type Everything = dict[str, list[str]]


def everything(engine: Engine) -> Everything:
    """Every row of every table as text."""
    with engine.connect() as connection:
        return {
            table: sorted(connection.execute(text(f'SELECT t::text FROM "{table}" t')).scalars())
            for table in tables(engine)
        }


def tables(engine: Engine) -> list[str]:
    with engine.connect() as connection:
        found = connection.execute(
            text("SELECT tablename FROM pg_tables WHERE schemaname = 'public' ORDER BY 1")
        )
        return list(found.scalars())


@pytest.fixture
def full(demo_database: Engine) -> Engine:
    """Rows of Alpaca (AA), Finnhub (BB), the SEC (CC) and of nobody (EE), and the demo."""
    with demo_database.begin() as connection:
        connection.exec_driver_sql(ROWS, execution_options={"no_parameters": True})
    return demo_database


@pytest.fixture
def root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    folder = tmp_path / "repo"
    folder.mkdir()
    monkeypatch.setattr(cli, "ROOT", folder)
    return folder


@pytest.fixture
def run(root: Path, monkeypatch: pytest.MonkeyPatch) -> Purge:
    monkeypatch.delenv("RUN_MODE", raising=False)

    def start(engine: Engine, *more: str, source: str = "alpaca", typed: str = "") -> int:
        url = engine.url.render_as_string(hide_password=False)
        monkeypatch.setenv("DATABASE_URL", url)
        monkeypatch.setattr(cli, "get_engine", lambda: engine)
        monkeypatch.setattr("builtins.input", lambda _: typed)
        return main(["purge", "--source", source, *more])

    return start


def put(path: Path, content: str = "1") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content)
    return path


def manifest(folder: Path, *sources: str) -> Path:
    return put(folder / "manifest.json", json.dumps({"sources": sources}))


# --- the database


def test_every_table_is_in_the_scope_or_has_a_reason(database: Engine) -> None:
    listed = [*purge.TABLES, *purge.KEPT]
    assert len(listed) == len(set(listed))
    assert set(tables(database)) == set(listed)
    assert all(purge.KEPT.values())
    with database.connect() as connection:
        columns = connection.execute(
            text(
                "SELECT table_name, column_name FROM information_schema.columns "
                "WHERE table_schema = 'public' AND column_name IN ('source', 'sources')"
            )
        ).all()
    assert {t for t, column in columns if column == "source"} - set(purge.KEPT) == {
        *purge.BY_SOURCE
    }
    assert {t for t, column in columns if column == "sources"} - set(purge.KEPT) == {
        *purge.DERIVED,
        *purge.EMPTIED,
    }


def test_the_test_has_a_row_in_every_table_of_the_scope(full: Engine) -> None:
    rows = everything(full)
    for table in purge.TABLES:
        assert any("alpaca" in row for row in rows[table]), table


@pytest.mark.parametrize(
    ("source", "name", "other"), [("alpaca", "AA", "BB"), ("finnhub", "BB", "AA")]
)
def test_only_what_is_of_the_source_is_deleted(
    full: Engine,
    run: Purge,
    capsys: pytest.CaptureFixture[str],
    source: str,
    name: str,
    other: str,
) -> None:
    before = everything(full)
    assert run(full, "--yes", source=source) == 0
    now = everything(full)
    for table in purge.KEPT:
        assert now[table] == before[table], table
    for table in purge.BY_SOURCE:
        gone = [row for row in before[table] if f",{source}" in row]
        assert len(gone) == (2 if table == "data_gaps" else 1)
        assert now[table] == sorted(set(before[table]) - set(gone)), table
    for table in purge.DERIVED:  # of the source, and of nobody. The demo stays
        assert set(now[table]) < set(before[table])
        assert len(before[table]) - len(now[table]) == 2, table
        assert not any(source in row for row in now[table])
    with full.connect() as connection:
        runs = connection.execute(
            text(
                "SELECT strategy, equity IS NULL AND purged_at IS NOT NULL AS empty, metrics "
                "FROM backtest_runs JOIN strategy_families f ON f.id = family_id "
                "WHERE f.name = 'real'"
            )
        ).all()
        command = "SELECT kind, result IS NULL AS empty FROM jobs WHERE request <> '{}'"
        jobs = {row.kind: row.empty for row in connection.execute(text(command))}
        visitor = connection.execute(
            text("SELECT result FROM jobs WHERE kind = 'visitor'")
        ).scalar_one()
    assert {row.strategy: row.empty for row in runs} == {
        name: True,
        "EE": True,
        other: False,
        "CC": False,
    }
    assert all(row.metrics == {"sharpe": 1} for row in runs)
    assert {key: jobs[key] for key in ("AA", "BB", "CC", "EE")} == {
        name: True,
        "EE": True,
        other: False,
        "CC": False,
    }
    assert visitor == {"x": 1}
    assert "SUCCEEDED" in capsys.readouterr().out
    # Again: nothing is left to do, and nothing changes.
    assert run(full, "--yes", source=source) == 0
    assert everything(full) == now


@pytest.mark.parametrize(
    "status", ["queued", "running", "succeeded", "failed", "cancelled", "interrupted"]
)
def test_the_target_of_a_simulation_goes_in_every_status(
    full: Engine, run: Purge, capsys: pytest.CaptureFixture[str], status: str
) -> None:
    """A price that the owner typed. Such a job has no result, or not yet."""
    add = """
        INSERT INTO jobs (kind, scope, status, request, sources, session_id) VALUES
          ('price', 'owner', :status, '{"target_price": 1.5, "seed": 1}', '{alpaca}', NULL),
          ('price', 'owner', :status, '{"target_price": 2.5, "seed": 2}', '{sec_edgar}', NULL),
          ('price', 'demo', :status, '{"target_price": 3.5, "seed": 3}', '{synthetic}', 'x')
    """
    with full.begin() as connection:
        connection.execute(text(add.replace(": ", r"\: ")), {"status": status})
    assert run(full, "--dry-run") == 0
    assert "jobs: 3 (emptied" in capsys.readouterr().out  # with AA and EE
    assert run(full, "--yes") == 0
    with full.connect() as connection:
        rows = connection.execute(
            text("SELECT request, status FROM jobs WHERE kind = 'price' ORDER BY request->'seed'")
        ).all()
    assert [row.request for row in rows] == [
        {"seed": 1},
        {"seed": 2, "target_price": 2.5},
        {"seed": 3, "target_price": 3.5},
    ]
    cut_off = "interrupted" if status == "running" else status
    assert {row.status for row in rows} == {cut_off}


def test_the_demo_alone_does_not_change(demo_database: Engine, run: Purge) -> None:
    before = everything(demo_database)
    assert run(demo_database, "--yes") == 0
    assert everything(demo_database) == before


def test_a_dry_run_and_a_wrong_name_change_nothing(
    full: Engine, run: Purge, root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    file = put(root / "data/raw/alpaca/x.json")
    before = everything(full)
    assert run(full, "--dry-run") == 0
    shown = capsys.readouterr().out
    for part in (
        "prices_daily: 1",
        "data_gaps: 2",
        "backtest_runs: 2 (emptied",
        "files of alpaca: 1",
        "data/raw/alpaca: 1",
        "nothing was deleted",
        "in .env",
        "Time Machine",
    ):
        assert part in shown
    for typed in ("", "yes", "Alpaca", "finnhub"):
        assert run(full, typed=typed) == 1
    assert everything(full) == before
    assert file.exists()


def test_everything_is_shown_before_the_question(
    full: Engine,
    run: Purge,
    root: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    file = put(root / "data/raw/alpaca/x.json")
    before = everything(full)
    asked = []

    def ask(question: str) -> str:
        shown = capsys.readouterr().out
        assert all(f"  {table}: " in shown for table in purge.TABLES)
        assert "data/raw/alpaca: 1" in shown
        assert (everything(full), file.exists()) == (before, True)
        asked.append(question)
        return "alpaca"

    assert run(full, "--dry-run") == 0  # sets the environment
    capsys.readouterr()
    monkeypatch.setattr("builtins.input", ask)
    assert main(["purge", "--source", "alpaca"]) == 0
    assert len(asked) == 1
    assert not (root / "data/raw/alpaca").exists()


def test_a_failure_in_the_database_deletes_nothing(
    full: Engine, run: Purge, root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    file = put(root / "data/raw/alpaca/x.json")
    before = everything(full)
    monkeypatch.setitem(purge.EMPTIED, "jobs", (*purge.EMPTIED["jobs"][:2], "status = 'x'"))
    assert run(full, "--yes") == 1
    assert everything(full) == before
    assert file.exists()


def test_what_is_left_is_a_failure_with_its_table(
    full: Engine, run: Purge, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(purge, "delete", lambda *_: None)
    assert run(full, "--yes") == 1
    assert "PROBLEM: prices_daily still has 1 rows" in capsys.readouterr().out


def test_the_values_are_not_on_the_disk_any_more(full: Engine, run: Purge) -> None:
    sizes = "SELECT pg_relation_size('prices_daily')"
    with full.begin() as connection:
        connection.exec_driver_sql(
            "INSERT INTO prices_daily SELECT i.id, d, 1, 1, 1, 1, 1, 1, 'alpaca', 0 "
            "FROM instruments i, generate_series('2000-01-01'::date, '2020-01-01', '1 day') d "
            "WHERE i.symbol = 'AA' AND i.market = 'US'"
        )
        before = connection.exec_driver_sql(sizes).scalar_one()
    assert run(full, "--yes") == 0
    with full.connect() as connection:
        assert connection.exec_driver_sql(sizes).scalar_one() < before


@pytest.mark.parametrize("mode", ["hosted", "x", ""])
def test_not_on_a_server(
    full: Engine, run: Purge, monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    before = everything(full)
    monkeypatch.setenv("RUN_MODE", mode)
    assert run(full, "--yes") == 1
    assert everything(full) == before


def test_only_known_sources(full: Engine, run: Purge) -> None:
    for source in ("sec_edgar", "synthetic", "manual"):
        with pytest.raises(SystemExit):
            run(full, "--yes", source=source)


# --- files


def test_files_go_by_their_manifest(
    database: Engine, run: Purge, root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    data = root / "data"
    manifest(data / "snapshots/both", "sec_edgar", "Alpaca")
    manifest(data / "private/research/old", "sec_edgar")
    gone = [
        put(data / "raw/alpaca/a/x.json"),
        put(data / "snapshots/both/prices.csv"),
        put(data / "snapshots/both/deep/er/x.csv"),
        data / "snapshots/both/manifest.json",
    ]
    stay = [
        put(data / "raw/sec_edgar/x.json"),
        put(data / "reference/alpaca.csv"),
        put(data / "private/research/old/x.csv"),
        data / "private/research/old/manifest.json",
        put(root / "backups/x.dump"),
        put(root / "alpaca.csv"),
    ]
    assert run(database, "--yes") == 0
    assert not any(path.exists() for path in gone)
    assert all(path.exists() for path in stay)
    assert not (data / "snapshots/both").exists()
    assert (data / "snapshots").is_dir()
    assert "1 files in backups/" in capsys.readouterr().out


@pytest.mark.parametrize(
    "content",
    [
        None,
        "",
        "[]",
        "{}",
        '{"sources": []}',
        '{"sources": "alpaca"}',
        '{"sources": ["sec", 1]}',
        '{"sources": ["alpaca", ""]}',
    ],
)
def test_files_without_a_source_stay_and_are_told(
    database: Engine,
    run: Purge,
    root: Path,
    capsys: pytest.CaptureFixture[str],
    content: str | None,
) -> None:
    folder = root / "data/private/research"
    files = [put(folder / "a.csv"), put(folder / "b.csv"), put(root / "data/raw/loose.json")]
    put(folder / ".DS_Store")
    if content is not None:
        files.append(put(folder / "manifest.json", content))
    for more in ("--dry-run", "--yes"):
        assert run(database, more) == 3
        shown = capsys.readouterr().out
        assert f"NOT deleted: {len(files)}" in shown
        assert f"data/private/research: {len(files) - 1}" in shown
        assert "data/raw: 1" in shown
        assert "manifest.json" in shown
    assert all(path.exists() for path in files)
    manifest(folder, "alpaca")  # what the owner is told to do
    files[2].unlink()
    assert run(database, "--yes") == 0
    assert not folder.exists()


def test_a_manifest_below_another_one_decides(database: Engine, run: Purge, root: Path) -> None:
    top = root / "data/snapshots/top"
    manifest(top, "alpaca")
    manifest(top / "official", "sec_edgar")
    kept = put(top / "official/x.csv")
    gone = put(top / "x.csv")
    assert run(database, "--yes") == 0
    assert (kept.exists(), gone.exists()) == (True, False)


def test_raw_folders_go_by_their_name(
    database: Engine, run: Purge, root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    raw = root / "data/raw"
    gone = [put(raw / name) for name in ("alpaca/x.json", "alpaca_spike/a.json")]
    gone.append(put(raw / "alpaca_spike/deep/b.json"))
    others = ("sec_edgar", "sec_spike", "yfinance_spike", "gemini_spike", "finnhub_spike")
    stay = [put(raw / name / "x.json") for name in others]
    (raw / "empty").mkdir()
    assert run(database, "--dry-run") == 0
    shown = capsys.readouterr().out
    for part in ("files of alpaca: 3", "data/raw/alpaca_spike: 1", "data/raw/alpaca_spike/deep: 1"):
        assert part in shown
    assert not any(name in shown for name in others)
    assert all(path.exists() for path in (*gone, *stay))
    assert run(database, "--yes") == 0
    assert "SUCCEEDED" in capsys.readouterr().out
    assert not (raw / "alpaca").exists()
    assert not (raw / "alpaca_spike").exists()
    assert all(path.exists() for path in stay)
    assert run(database, "--yes", source="finnhub") == 0
    assert [path.exists() for path in stay] == [True, True, True, True, False]


@pytest.mark.parametrize("name", ["old_prices", "alpacas", "my_alpaca", "Alpaca-old"])
def test_a_raw_folder_with_an_unknown_name_stays_and_is_told(
    database: Engine, run: Purge, root: Path, capsys: pytest.CaptureFixture[str], name: str
) -> None:
    folder = root / "data/raw" / name
    file = put(folder / "x.json")
    gone = put(root / "data/raw/alpaca_spike/x.json")
    for more in ("--dry-run", "--yes"):
        assert run(database, more) == 3
        shown = capsys.readouterr().out
        assert "NOT deleted: 1" in shown
        assert f"data/raw/{name}: 1" in shown
    assert "PARTIAL" in shown
    assert (file.exists(), gone.exists()) == (True, False)
    manifest(folder, "sec_edgar")  # what the owner is told to do
    assert run(database, "--yes") == 0
    assert file.exists()
    manifest(folder, "alpaca")
    assert run(database, "--yes") == 0
    assert not folder.exists()


def test_the_raw_folders_that_our_code_writes_are_known() -> None:
    top = Path(__file__).parents[2]
    files = [*(top / "scripts/spikes").glob("*.py"), top / "pipelines/jobs/cli.py"]
    names = {n for file in files for n in re.findall(r'"data/raw/(\w+)"', file.read_text())}
    assert {"alpaca_spike", "sec_edgar"} <= names
    assert [n for n in names if not any(purge._is_of(n, known) for known in purge.KNOWN)] == []


@pytest.mark.parametrize(
    "where",
    [
        *("data", "data/raw", "data/raw/alpaca", "data/raw/alpaca_spike", "data/raw/unknown"),
        *("data/snapshots", "data/private"),
    ],
)
def test_a_folder_that_is_a_link_is_not_followed(
    database: Engine, run: Purge, root: Path, tmp_path: Path, where: str
) -> None:
    outside = tmp_path / "outside"
    manifest(outside, "alpaca")
    for name in ("x.csv", "alpaca/x.csv", "raw/alpaca_spike/x.csv", "snapshots/x.csv"):
        put(outside / name)
    manifest(outside / "snapshots", "alpaca")
    before = sorted(outside.rglob("*"))
    link = root / where
    link.parent.mkdir(parents=True, exist_ok=True)
    link.symlink_to(outside)
    assert run(database, "--yes") == 3
    assert sorted(outside.rglob("*")) == before
    assert link.is_symlink()


def test_links_inside_a_folder_are_not_followed(
    database: Engine, run: Purge, root: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    outside = put(tmp_path / "outside/x.csv")
    folder = root / "data/snapshots/one"
    manifest(folder, "alpaca")
    gone = put(folder / "y.csv")
    (folder / "file.csv").symlink_to(outside)
    (folder / "folder").symlink_to(outside.parent)
    assert run(database, "--yes") == 3
    assert outside.exists()
    assert not gone.exists()
    assert "links, NOT followed and NOT deleted: 2" in capsys.readouterr().out


def test_a_manifest_that_is_a_link_says_nothing(
    database: Engine, run: Purge, root: Path, tmp_path: Path
) -> None:
    file = put(root / "data/snapshots/one/x.csv")
    (file.parent / "manifest.json").symlink_to(manifest(tmp_path / "outside", "alpaca"))
    assert run(database, "--yes") == 3
    assert file.exists()


@pytest.mark.skipif(os.geteuid() == 0, reason="root can delete everything")
def test_a_file_that_cannot_be_deleted(
    database: Engine, run: Purge, root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The manifest stays with it, so the next run still knows its source."""
    folder = root / "data/snapshots/one"
    kept = manifest(folder, "alpaca")
    file = put(folder / "locked/x.csv")
    file.parent.chmod(0o500)
    try:
        assert run(database, "--yes") == 1
        assert "1 files could not be deleted" in capsys.readouterr().out
        assert kept.exists()
    finally:
        file.parent.chmod(0o700)
    assert run(database, "--yes") == 0
    assert not folder.exists()


# --- the trial database


@pytest.mark.parametrize("ours", [True, False])
def test_only_a_trial_database_with_the_mark_is_deleted(
    database: Engine, run: Purge, capsys: pytest.CaptureFixture[str], ours: bool
) -> None:
    url = database.url.render_as_string(hide_password=False)
    name = f"{database.url.database}_trial"
    server = create_engine(database.url, isolation_level="AUTOCOMMIT")
    try:
        with server.connect() as connection:
            connection.execute(text(f'CREATE DATABASE "{name}" TEMPLATE template0'))
            if ours:
                connection.execute(text(f"COMMENT ON DATABASE \"{name}\" IS '{trial.MARK}'"))
        assert run(database, "--yes", source="finnhub") == 0  # it has nothing of Finnhub
        assert run(database, "--dry-run") == (0 if ours else 3)
        assert trial.state(url) is ours
        capsys.readouterr()
        assert run(database, "--yes") == (0 if ours else 3)
        assert trial.state(url) is (None if ours else False)
        assert ("it stays" in capsys.readouterr().out) is not ours
    finally:
        with server.connect() as connection:
            connection.execute(text(f'DROP DATABASE IF EXISTS "{name}"'))
        server.dispose()

"""The queue: one job after the other, a cancel, and the end of the API (spec 02, section 7)."""

import os
import signal
import socket
import subprocess
import sys
import time
from collections.abc import Iterator, Mapping
from pathlib import Path
from threading import Event, Thread
from typing import Any

import httpx2 as httpx
import pytest
from app.db import queue
from app.db.read import Reader
from app.limits import Limiter
from app.logs import JsonLines
from app.services import calculate as calculation
from app.worker import Result, Tick, Worker
from fastapi.testclient import TestClient
from quanttouchstone.backtest import trials
from quanttouchstone.backtest.validation import evaluate
from sqlalchemy import Engine, text
from sqlalchemy.exc import OperationalError

from apps.api.tests.lab import (
    SESSION,
    V1,
    ask,
    change,
    drain,
    error,
    family,
    n_trials,
    number,
    request,
)
from pipelines.cli import main
from pipelines.jobs import cli, purge

BIG = {"fast": list(range(5, 45)), "slow": list(range(50, 100))}  # 2,000 sets, for many seconds
ROOT = Path(__file__).parents[3]


def worker_of(client: TestClient) -> Worker:
    worker: Worker = client.app.state.worker  # type: ignore[attr-defined]
    return worker


def statuses(engine: Engine) -> list[str]:
    """Of the runs, in the order in which they were asked for."""
    with engine.connect() as connection:
        return list(
            connection.execute(
                text("SELECT status FROM jobs WHERE kind = 'backtest' ORDER BY created_at")
            ).scalars()
        )


@pytest.fixture
def paused(monkeypatch: pytest.MonkeyPatch) -> Iterator[tuple[Event, Event, list[int]]]:
    """A run stops inside its third config until the test lets it go on."""
    inside, go_on, done = Event(), Event(), [0]

    def slow(*arguments: Any) -> Any:
        done[0] += 1
        if done[0] == 3:
            inside.set()
            assert go_on.wait(20)
        return evaluate(*arguments)

    monkeypatch.setattr(trials, "evaluate", slow)
    yield inside, go_on, done
    go_on.set()


def in_thread(client: TestClient) -> Thread:
    thread = Thread(target=drain, args=(client,), daemon=True)
    thread.start()
    return thread


def test_a_cancel_stops_between_two_configs(
    owner: TestClient, long_market: Engine, paused: tuple[Event, Event, list[int]]
) -> None:
    inside, go_on, done = paused
    one = family(owner)
    body = request(one, number(owner, "ZQLONG"), grid=BIG)
    job = ask(owner, "POST", "/backtests", 202, body)["data"]["job_id"]
    thread = in_thread(owner)
    assert inside.wait(20)
    assert ask(owner, "GET", f"/jobs/{job}")["data"]["status"] == "running"
    answer = ask(owner, "DELETE", f"/jobs/{job}")["data"]
    assert (answer["status"], answer["resource_id"]) == ("cancelled", None)
    go_on.set()
    thread.join(5)
    assert not thread.is_alive()
    assert done[0] == 3  # of 2,000
    assert (statuses(long_market), n_trials(owner, one)) == (["cancelled"], 0)
    assert error(owner, "GET", f"/backtests/{job}", 404)
    assert error(owner, "DELETE", f"/jobs/{job}", 409) == ("CONFLICT", {"status": "cancelled"})


def test_the_end_of_the_api_stops_between_two_configs(
    visitor: TestClient, mixed_database: Engine, paused: tuple[Event, Event, list[int]]
) -> None:
    inside, go_on, done = paused
    one = family(visitor)
    body = request(one, number(visitor, "DM01"), grid=BIG)
    with visitor:  # with the thread of the worker, as in the real API
        ask(visitor, "POST", "/backtests", 202, body)
        ask(visitor, "POST", "/backtests", 202, request(one, body["instrument_id"]))
        assert inside.wait(20)
        go_on.set()
        worker_of(visitor)._closing.set()
        started = time.monotonic()
    assert time.monotonic() - started < 3
    assert done[0] < 20
    assert (statuses(mixed_database), n_trials(visitor, one)) == (["interrupted", "queued"], 0)


def test_a_cancel_after_the_last_config(
    owner: TestClient, long_market: Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Between the end of the calculation and the write: the cancel wins, and nothing is kept."""
    one = family(owner)
    job = ask(owner, "POST", "/backtests", 202, request(one, number(owner, "ZQLONG")))
    real = worker_of(owner)._tasks["backtest"]

    def late(*arguments: Any) -> Result:
        result = real(*arguments)
        ask(owner, "DELETE", f"/jobs/{job['data']['job_id']}")
        return result

    monkeypatch.setitem(worker_of(owner)._tasks, "backtest", late)  # type: ignore[arg-type]
    drain(owner)
    assert (statuses(long_market), n_trials(owner, one)) == (["cancelled"], 0)


def test_what_was_cut_off_and_what_waited(visitor: TestClient, mixed_database: Engine) -> None:
    one = family(visitor)
    body = request(one, number(visitor, "DM01"))
    for _ in range(3):
        ask(visitor, "POST", "/backtests", 202, body)
    assert queue.take_next(mixed_database) is not None  # and then the computer lost its power
    with visitor:
        for _ in range(100):
            if statuses(mixed_database) == ["interrupted", "succeeded", "succeeded"]:
                break
            time.sleep(0.05)
    assert statuses(mixed_database) == ["interrupted", "succeeded", "succeeded"]


def test_a_job_in_the_queue_is_cancelled(visitor: TestClient, mixed_database: Engine) -> None:
    one = family(visitor)
    body = request(one, number(visitor, "DM01"))
    first, second = (ask(visitor, "POST", "/backtests", 202, body) for _ in range(2))
    ask(visitor, "DELETE", f"/jobs/{first['data']['job_id']}")
    drain(visitor)
    assert statuses(mixed_database) == ["cancelled", "succeeded"]
    for done in (second["data"]["job_id"], one):  # a family of the demo is a finished job
        found = error(visitor, "DELETE", f"/jobs/{done}", 409)
        assert found == ("CONFLICT", {"status": "succeeded"})


def test_five_jobs_wait_and_not_more(
    visitor: TestClient, owner: TestClient, long_market: Engine
) -> None:
    mine = request(family(visitor), number(visitor, "DM01"), grid={"fast": [10, 20]})
    his = request(family(owner), number(owner, "ZQLONG"))
    ask(visitor, "POST", "/backtests", 202, mine)
    assert queue.take_next(long_market) is not None  # the one that runs is not counted
    seconds = [
        ask(client, "POST", "/backtests", 202, body)["data"]["estimated_seconds"]
        for client, body in ((visitor, mine), (owner, his), (visitor, mine), (owner, his))
    ]
    big = request(mine["family_id"], mine["instrument_id"], grid=BIG)
    seconds.append(ask(visitor, "POST", "/backtests", 202, big)["data"]["estimated_seconds"])
    assert (seconds[0], seconds[-1]) == (1, 13)
    for client, body in ((visitor, mine), (owner, his)):  # one queue for everybody
        assert error(client, "POST", "/backtests", 429, body) == ("QUEUE_FULL", {})
    assert len(statuses(long_market)) == 6


def test_jobs_for_each_minute(visitor: TestClient, owner: TestClient, long_market: Engine) -> None:
    for client, limit, symbol in ((visitor, 5, "DM01"), (owner, 30, "ZQLONG")):
        body = request(family(client), number(client, symbol))
        client.app.state.limiter = Limiter(lambda: 100.0)  # type: ignore[attr-defined]
        for _ in range(limit):
            assert client.post(f"{V1}/backtests", json=body).status_code == 202
            change(long_market, "UPDATE jobs SET status = 'cancelled' WHERE status = 'queued'")
        answer = client.post(f"{V1}/backtests", json=body)
        assert answer.json()["error"]["code"] == "RATE_LIMITED"
        assert answer.json()["error"]["details"]["per_minute"] == limit
        assert client.post(f"{V1}/backtests/preview", json=body).status_code == 200


def test_a_job_that_fails(
    owner: TestClient,
    long_market: Engine,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    one = family(owner)
    body = request(one, number(owner, "ZQLONG"))
    job = ask(owner, "POST", "/backtests", 202, body)["data"]["job_id"]
    change(long_market, "DELETE FROM prices_daily WHERE source = 'alpaca'")
    drain(owner)
    found = ask(owner, "GET", f"/jobs/{job}")["data"]
    assert (found["status"], found["error_code"]) == ("failed", "INSUFFICIENT_DATA")
    assert (found["resource_id"], n_trials(owner, one)) == (None, 0)

    def broken(reader: Reader, sent: Mapping[str, Any], tick: Tick) -> Result:
        raise RuntimeError("secret-value")

    monkeypatch.setitem(worker_of(owner)._tasks, "backtest", broken)  # type: ignore[arg-type]
    change(long_market, "UPDATE jobs SET status = 'queued', error_code = NULL")
    drain(owner)
    assert ask(owner, "GET", f"/jobs/{job}")["data"]["error_code"] == "INTERNAL"
    written = " ".join(JsonLines().format(record) for record in caplog.records)
    assert "RuntimeError at " in written and "secret-value" not in written


def test_nothing_is_kept_if_one_row_is_refused(
    owner: TestClient, long_market: Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The run, its trials and the end of the job are one transaction."""
    one = family(owner)
    monkeypatch.setattr(calculation, "_equity", lambda *_: {"strategy": [float("nan")]})
    ask(owner, "POST", "/backtests", 202, request(one, number(owner, "ZQLONG")))
    drain(owner)
    assert (statuses(long_market), n_trials(owner, one)) == (["failed"], 0)


def test_the_progress_and_the_end_of_the_time(
    visitor: TestClient, mixed_database: Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("app.worker.REPORT_SECONDS", 0)
    seen = []
    real = queue.report

    def report(engine: Engine, job_id: Any, progress: float) -> bool:
        seen.append(progress)
        if len(seen) == 3:
            change(engine, "UPDATE jobs SET expires_at = now()")
        return real(engine, job_id, progress)

    monkeypatch.setattr(queue, "report", report)
    grid = {"fast": [10, 11, 12, 13, 14]}
    ask(
        visitor,
        "POST",
        "/backtests",
        202,
        request(family(visitor), number(visitor, "DM01"), grid=grid),
    )
    drain(visitor)
    assert seen == pytest.approx([0, 1 / 6, 2 / 6])  # and not one config more
    with mixed_database.connect() as connection:
        assert (
            connection.execute(text("SELECT count(*) FROM jobs WHERE result ? 'run'")).scalar_one()
            == 0
        )


def purge_in_thread(monkeypatch: pytest.MonkeyPatch, root: Path) -> tuple[Thread, list[int]]:
    """`qts purge` on the database of the API, with an empty folder for its files."""
    monkeypatch.setattr(cli, "ROOT", root)
    codes: list[int] = []
    command = ["purge", "--source", "alpaca", "--yes"]
    thread = Thread(target=lambda: codes.append(main(command)), daemon=True)
    thread.start()
    return thread, codes


def test_a_purge_and_a_run_that_has_read_the_prices(
    owner: TestClient,
    long_market: Engine,
    paused: tuple[Event, Event, list[int]],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """The run must not store its daily values after the purge has deleted all of them."""
    inside, go_on, _ = paused
    monkeypatch.setattr(purge, "WAIT", "1s")  # the run also keeps VACUUM from its tables
    body = request(family(owner), number(owner, "ZQLONG"), grid={"fast": [10, 20, 30, 40]})
    ask(owner, "POST", "/backtests", 202, body)
    worker = in_thread(owner)
    assert inside.wait(20)
    purging, codes = purge_in_thread(monkeypatch, tmp_path)
    purging.join(4)  # without a lock, it is finished here
    go_on.set()
    worker.join(20)
    purging.join(20)
    assert not worker.is_alive() and not purging.is_alive()
    with long_market.connect() as connection:
        left = connection.execute(
            text("SELECT count(*) FROM backtest_runs WHERE equity IS NOT NULL")
        ).scalar_one()
    assert (left, codes) == (0, [0])


def test_a_purge_does_not_wait_for_the_whole_queue(
    owner: TestClient,
    long_market: Engine,
    paused: tuple[Event, Event, list[int]],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """It takes its turn after the job that runs. What waited finds no prices, and says so."""
    inside, go_on, _ = paused
    one = family(owner)
    body = request(one, number(owner, "ZQLONG"))
    first = ask(owner, "POST", "/backtests", 202, body | {"grid": {"fast": [10, 20, 30]}})
    others = [ask(owner, "POST", "/backtests", 202, body) for _ in range(3)]
    worker = in_thread(owner)
    assert inside.wait(20)
    purging, codes = purge_in_thread(monkeypatch, tmp_path)
    for _ in range(200):  # until it waits for the lock
        with long_market.connect() as connection:
            query = text(
                "SELECT count(*) FROM pg_locks WHERE locktype = 'advisory' AND NOT granted"
            )
            if connection.execute(query).scalar_one():
                break
        time.sleep(0.05)
    go_on.set()
    worker.join(30)
    purging.join(30)
    assert codes == [0] and not worker.is_alive()
    assert statuses(long_market) == ["succeeded", *["failed"] * 3]
    for sent in others:
        job = ask(owner, "GET", f"/jobs/{sent['data']['job_id']}")["data"]
        assert (job["error_code"], job["resource_id"]) == ("INSUFFICIENT_DATA", None)
    assert n_trials(owner, one) == 3  # only those of the job before the purge
    data = ask(owner, "GET", f"/backtests/{first['data']['job_id']}")["data"]
    assert data["notes"]["equity"]["empty"] == "PURGED"


def test_a_purge_that_waited_too_long_deletes_nothing(
    owner: TestClient,
    long_market: Engine,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(purge, "JOB_SECONDS", 1)
    with queue.only_worker(long_market) as mine:
        assert mine
        purging, codes = purge_in_thread(monkeypatch, tmp_path)
        purging.join(20)
    assert codes == [1]
    assert "nothing was deleted, because a job of the API still runs" in capsys.readouterr().err
    with long_market.connect() as connection:
        query = text("SELECT count(*) FROM prices_daily WHERE source = 'alpaca'")
        assert connection.execute(query).scalar_one() > 0
    purging, codes = purge_in_thread(monkeypatch, tmp_path)  # and nobody holds the lock any more
    purging.join(20)
    assert codes == [0]


def test_a_worker_that_lost_its_lock_stores_nothing(
    owner: TestClient, long_market: Engine, paused: tuple[Event, Event, list[int]]
) -> None:
    """Its connection ended, for example with a new start of Postgres. The purge does not wait."""
    inside, go_on, _ = paused
    body = request(family(owner), number(owner, "ZQLONG"), grid={"fast": [10, 20, 30]})
    ask(owner, "POST", "/backtests", 202, body)
    worker = Thread(target=pytest.raises, args=(OperationalError, drain, owner), daemon=True)
    worker.start()
    assert inside.wait(20)
    change(
        long_market,
        "SELECT pg_terminate_backend(pid) FROM pg_locks WHERE locktype = 'advisory' AND granted",
    )
    with queue.no_worker(long_market, 10) as free:
        assert free
        go_on.set()
        worker.join(20)
        assert statuses(long_market) == ["interrupted"]
    with long_market.connect() as connection:
        assert connection.execute(text("SELECT count(*) FROM backtest_runs")).scalar_one() == 0


def test_only_one_worker_for_a_database(visitor: TestClient, mixed_database: Engine) -> None:
    ask(visitor, "POST", "/backtests", 202, request(family(visitor), number(visitor, "DM01")))
    with queue.only_worker(mixed_database) as mine:
        assert mine
        thread = in_thread(visitor)
        thread.join(0.5)
        assert thread.is_alive() and statuses(mixed_database) == ["queued"]
    thread.join(10)
    assert statuses(mixed_database) == ["succeeded"]


def test_the_database_comes_back(
    visitor: TestClient,
    mixed_database: Engine,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    ask(visitor, "POST", "/backtests", 202, request(family(visitor), number(visitor, "DM01")))
    monkeypatch.setattr("app.worker.RETRY_SECONDS", 0.05)
    worker = worker_of(visitor)
    real, calls = worker._engine, [0]

    def away() -> Engine:
        calls[0] += 1
        if calls[0] < 4:
            raise OperationalError("secret-address", {}, Exception("secret-address"))
        return real()

    worker._engine = away
    with visitor:
        for _ in range(100):
            if statuses(mixed_database) == ["succeeded"]:
                break
            time.sleep(0.05)
    assert statuses(mixed_database) == ["succeeded"]
    lines = [JsonLines().format(one) for one in caplog.records if one.name == "app.worker"]
    assert sum("the worker waits" in line for line in lines) == 1  # once, not at each try
    assert "secret" not in "".join(lines)


def test_ctrl_c_in_the_middle_of_a_grid_and_of_an_audit(mixed_database: Engine) -> None:
    """The real server: it ends at once, and the next start does what waited."""
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    environment = {
        **{name: os.environ[name] for name in ("PATH", "HOME") if name in os.environ},
        "RUN_MODE": "local",
        "API_JWT_SECRET": "x" * 32,
        "DATABASE_URL": mixed_database.url.render_as_string(hide_password=False),
    }
    command = [
        *(sys.executable, "-m", "uvicorn", "app.main:create_app", "--factory"),
        *("--host", "127.0.0.1", "--port", str(port)),
    ]

    def start() -> subprocess.Popen[bytes]:
        server = subprocess.Popen(
            command, env=environment, cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
        )
        for _ in range(200):
            try:
                if client.get("/healthz").status_code == 200:
                    return server
            except httpx.TransportError:
                time.sleep(0.1)
        server.kill()
        pytest.fail("the server did not start")

    def wait(job: str, status: str) -> None:
        for _ in range(200):
            found = client.get(f"{V1}/jobs/{job}").json()["data"]
            if found["status"] == status and (status != "running" or found["progress"] > 0):
                return
            time.sleep(0.1)
        pytest.fail(f"the job is {found['status']}")

    with httpx.Client(
        base_url=f"http://127.0.0.1:{port}", headers={"X-Demo-Session": SESSION}
    ) as client:
        server = start()
        try:
            body = {"name": "f", "hypothesis": "h"}
            one = client.post(f"{V1}/families", json=body).json()["data"]["id"]
            found = client.get(f"{V1}/instruments/search?q=DM01").json()["data"]["items"]
            body = request(one, found[0]["id"], grid=BIG)
            big = client.post(f"{V1}/backtests", json=body).json()["data"]["job_id"]
            small = client.post(f"{V1}/backtests", json={**body, "grid": None}).json()
            wait(big, "running")
            started = time.monotonic()
            server.send_signal(signal.SIGINT)
            server.wait(10)
            assert time.monotonic() - started < 4
            assert statuses(mixed_database) == ["interrupted", "queued"]
            server = start()
            wait(small["data"]["job_id"], "succeeded")
            families = client.get(f"{V1}/families").json()["data"]["items"]
            assert families[0]["n_trials"] == 1  # nothing of the one that was cut off

            # An audit of 400 configs takes some seconds.
            grid = {"fast": BIG["fast"][:10], "slow": BIG["slow"][:40]}
            large = client.post(f"{V1}/backtests", json={**body, "grid": grid}).json()
            wait(large["data"]["job_id"], "succeeded")
            sent = client.post(f"{V1}/backtests/{large['data']['job_id']}/audit").json()
            wait(sent["data"]["job_id"], "running")
            started = time.monotonic()
            server.send_signal(signal.SIGINT)
            server.wait(10)
            assert time.monotonic() - started < 4
            with mixed_database.connect() as connection:
                query = text("SELECT status, result FROM jobs WHERE kind = 'audit'")
                assert tuple(connection.execute(query).one()) == ("interrupted", None)
        finally:
            server.kill()
            server.wait()

"""`qts backtest`, `qts audit` and `qts mc`: without limits, next to the API and its worker."""

import json
import os
import shlex
import signal
import stat
import subprocess
import sys
import time
import tomllib
from collections.abc import Callable
from pathlib import Path
from threading import Thread
from typing import Any
from uuid import UUID, uuid4

import pytest
from app.db import queue
from app.db.jobs import OwnerWriter
from app.services import requests
from app.services.requests import Limits
from fastapi.testclient import TestClient
from quanttouchstone.backtest import trials
from sqlalchemy import Engine, text

from apps.api.tests.lab import (
    OF_OWNER,
    ask,
    change,
    drain,
    error,
    family,
    n_trials,
    number,
    request,
    run,
    sizes,
)
from pipelines import research
from pipelines.cli import main
from pipelines.jobs import cli as jobs_cli
from pipelines.schedule import database as confirmed

ROOT = Path(__file__).parents[3]
CROSS = {"strategy": "sma_cross", "params": {"fast": 20, "slow": 100}}
GRID = {"fast": [18, 20, 22], "slow": [90, 100, 110]}
TINY = Limits(3, 200, 300, 200, 600)
"""So small that a normal request is above them, and its command is still quick."""


class Terminal:
    """Runs a command here and gives its exit code, its JSON and what the owner is told."""

    def __init__(self, capsys: pytest.CaptureFixture[str]) -> None:
        self._capsys = capsys

    def __call__(self, *words: str) -> tuple[int, Any, str]:
        self._capsys.readouterr()
        code = main(words)
        shown = self._capsys.readouterr()
        return code, json.loads(shown.out) if shown.out else None, shown.err


@pytest.fixture
def qts(capsys: pytest.CaptureFixture[str]) -> Terminal:
    return Terminal(capsys)


def body_of(**content: Any) -> tuple[str, str]:
    return "--json", json.dumps(content)


@pytest.fixture
def confirm(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Callable[[Engine], Path]:
    """The database of the test is the main one, as after `qts schedule database`."""

    def make(engine: Engine) -> Path:
        port = str(engine.url.port)
        monkeypatch.setenv("HOME", str(tmp_path))
        monkeypatch.setattr(confirmed, "PORT", port)
        mounts = [{"Type": "volume", "Name": "main-volume", "Destination": confirmed.DATA}]
        ports = {"5432/tcp": [{"HostPort": port}]}
        inspected = json.dumps(["/main", ports, mounts, {}])
        docker = tmp_path / "docker"
        docker.write_text(f"#!/bin/sh\n[ $1 = ps ] && echo id || echo {shlex.quote(inspected)}\n")
        docker.chmod(docker.stat().st_mode | stat.S_IXUSR)
        with engine.connect() as connection:
            name, system = confirmed.identity(connection)
        main_one = {
            "container": "main",
            "volume": "main-volume",
            "database": name,
            "system": system,
        }
        config = tmp_path / ".local/share/quanttouchstone/schedule.json"
        config.parent.mkdir(parents=True)
        config.write_text(json.dumps({"main": main_one, "docker": str(docker)}))
        return config

    return make


@pytest.fixture
def main_database(long_market: Engine, confirm: Callable[[Engine], Path]) -> Engine:
    confirm(long_market)
    return long_market


def in_a_shell(command: str, folder: Path) -> subprocess.CompletedProcess[str]:
    """Exactly this text, in a real shell. Only `uv` is another one: it starts what it is given."""
    uv = folder / "bin/uv"
    uv.parent.mkdir(exist_ok=True)
    uv.write_text(
        '#!/bin/sh\n[ "$1 $2 $3" = "run --env-file .env" ] || exit 9\nshift 3\nexec "$@"\n'
    )
    uv.chmod(0o755)
    path = os.pathsep.join([str(uv.parent), str(Path(sys.executable).parent), os.environ["PATH"]])
    return subprocess.run(
        ["/bin/sh", "-c", command],
        cwd=ROOT,
        env={**os.environ, "PATH": path},
        capture_output=True,
        text=True,
        timeout=60,
    )


# --- the demo: nothing is stored


def test_a_backtest_of_the_demo(visitor: TestClient, mixed_database: Engine, qts: Terminal) -> None:
    before = sizes(mixed_database)
    code, shown, said = qts("backtest", "run", "--demo", *body_of(symbol="DM01", **CROSS))
    assert code == 0
    assert sizes(mixed_database) == before
    assert "No trial was counted" in shown["note"] and "No trial was counted" in said
    assert "run_id" in shown["note"] and not {"id", "run_id", "family_id"} & shown["data"].keys()
    assert "WARNING" not in said
    # The same numbers as from the API.
    of_api = run(visitor, request(family(visitor), number(visitor, "DM01")))["data"]
    for name in ("metrics", "data_hash", "code_version", "start", "end", "costs", "rf"):
        assert shown["data"][name] == of_api[name]


def test_a_body_from_a_file(
    mixed_database: Engine, visitor: TestClient, qts: Terminal, tmp_path: Path
) -> None:
    file = tmp_path / "config.json"
    file.write_text(json.dumps({"symbol": "DM01", **CROSS}))
    assert qts("backtest", "run", "--demo", str(file))[0] == 0
    file.write_text("strategy: sma_cross")
    assert "not JSON" in qts("backtest", "run", "--demo", str(file))[2]
    assert "cannot be read" in qts("backtest", "run", "--demo", str(tmp_path / "x"))[2]


@pytest.mark.parametrize(
    ("body", "said"),
    [
        ({"symbol": "NOPE"}, "no instrument has this symbol"),
        ({"symbol": "ZQA"}, "no instrument has this symbol"),  # a real one
        ({"symbol": "DM01", "instrument_id": 1}, "not both"),
        ({"symbol": "DM01", "x": 1}, "x: Extra inputs"),
        ({"symbol": "DM01", "params": {"fast": 200, "slow": 100}}, "VALIDATION"),
        ({"symbol": "DM01", "family_id": str(uuid4())}, "leave family_id out"),
    ],
)
def test_wrong_requests(
    visitor: TestClient, qts: Terminal, body: dict[str, Any], said: str
) -> None:
    code, shown, told = qts("backtest", "run", "--demo", *body_of(**(CROSS | body)))
    assert (code, shown) == (1, None)
    assert said in told and "Traceback" not in told


def test_a_run_of_a_visitor(visitor: TestClient, mixed_database: Engine, qts: Terminal) -> None:
    """The commands read it by its id, and store nothing."""
    done = run(visitor, request(family(visitor), number(visitor, "DM01"), grid=GRID))["data"]["id"]
    before = sizes(mixed_database)
    code, shown, said = qts("audit", "run", done, "--demo", "--paths", "1000")
    assert code == 0 and "WARNING" not in said
    assert (shown["data"]["run_id"], shown["data"]["n_trials"]) == (done, 9)
    assert "id" not in shown["data"]
    for kind in ("bootstrap", "permutation", "cost_stress"):
        code, shown, _ = qts(
            "mc", "run", "--demo", "--kind", kind, *body_of(run_id=done, paths=200)
        )
        assert (code, shown["data"]["result"]["kind"]) == (0, kind)
    assert qts("mc", "run", "--demo", "--kind", "price", *body_of(symbol="DM01", paths=200))[0] == 0
    assert sizes(mixed_database) == before
    # Without --demo it is not found.
    assert "NOT_FOUND" in qts("audit", "run", done)[2]


# --- LIMIT_EXCEEDED names a command that works


def test_the_commands_of_the_demo(
    visitor: TestClient, mixed_database: Engine, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    one, instrument = family(visitor), number(visitor, "DM01")
    done = run(visitor, request(one, instrument))["data"]["id"]
    monkeypatch.setattr(requests, "LOCAL", TINY)
    grid = {"fast": [18, 20], "slow": [90, 100]}
    few = {"start": "2025-06-02", "end": "2025-10-01"}
    refused = {
        "/backtests": request(one, instrument, grid=grid, **few),
        "/backtests/preview": request(one, instrument),
        f"/backtests/{done}/walk-forward": None,
        f"/backtests/{done}/audit": {"paths": 1000, "seed": 7},
        "/montecarlo/bootstrap": {"run_id": done, "paths": 400, "drawdown_level": -0.1},
        "/montecarlo/price": {"instrument_id": instrument, "paths": 400, "target_price": 50.5},
    }
    before = sizes(mixed_database)
    shown = []
    for path, body in refused.items():
        code, details = error(visitor, "POST", path, 422, body)
        assert code == "LIMIT_EXCEEDED"
        assert shlex.split(details["command"])[-1] == "--demo"
        done_now = in_a_shell(details["command"], tmp_path)
        assert done_now.returncode == 0, done_now.stderr
        shown.append(json.loads(done_now.stdout)["data"])
    assert sizes(mixed_database) == before
    assert (len(shown[0]["configs"]), shown[0]["start"], shown[0]["end"]) == (4, *few.values())
    assert shown[1]["symbol"] == "DM01"
    assert (shown[3]["seed"], shown[3]["config"]["rounds"]) == (7, 1000)
    assert (shown[4]["result"]["rounds"], shown[4]["result"]["drawdown_level"]) == (400, -0.1)
    assert (shown[5]["symbol"], shown[5]["result"]["target_price"]) == ("DM01", 50.5)


def test_words_that_a_shell_would_read(
    visitor: TestClient, mixed_database: Engine, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A name of a parameter is free text until it is checked, so it must not become a command."""
    change(
        mixed_database,
        "UPDATE instruments SET symbol = :name WHERE symbol = 'DM02'",
        name="D'M $(touch x);`id`",
    )
    instrument = number(visitor, "D'M $(touch x);`id`")
    monkeypatch.setattr(requests, "LOCAL", TINY)
    details = error(
        visitor, "POST", "/montecarlo/price", 422, {"instrument_id": instrument, "paths": 400}
    )[1]
    done = in_a_shell(details["command"], tmp_path)
    assert done.returncode == 0, done.stderr
    assert json.loads(done.stdout)["data"]["symbol"] == "D'M $(touch x);`id`"
    assert not (ROOT / "x").exists()


def test_a_long_run_and_its_audit(
    owner: TestClient, main_database: Engine, monkeypatch: pytest.MonkeyPatch, qts: Terminal
) -> None:
    """Made by the command of the API. The API shows it, and names a command for the rest."""
    one = family(owner)
    monkeypatch.setattr(requests, "LOCAL", TINY)
    details = error(owner, "POST", "/backtests", 422, request(one, number(owner, "ZQLONG")))[1]
    assert "--demo" not in details["command"]
    code, shown, said = qts(*shlex.split(details["command"])[5:])
    assert code == 0, said
    done = shown["data"]["id"]
    assert ask(owner, "GET", f"/backtests/{done}")["data"]["metrics"] == shown["data"]["metrics"]
    for path in ("walk-forward", "sensitivity", "audit"):
        code, details = error(owner, "POST", f"/backtests/{done}/{path}", 422)
        assert (code, details["max_days"]) == ("LIMIT_EXCEEDED", 200)
        assert f"qts audit run {done}" in details["command"]
    code, shown, said = qts(*shlex.split(details["command"])[5:])
    assert code == 0, said
    found = ask(owner, "GET", f"/audits/{shown['data']['id']}")["data"]
    assert found == shown["data"]
    assert [
        item["id"] for item in ask(owner, "GET", f"/audits?backtest_id={done}")["data"]["items"]
    ] == [found["id"]]


# --- what is stored


def test_a_run_of_a_family(owner: TestClient, main_database: Engine, qts: Terminal) -> None:
    """One row in every table, as from the worker, with the id of its job."""
    ours, theirs = family(owner), family(owner)
    of_api = run(owner, request(theirs, number(owner, "ZQLONG"), grid=GRID))["data"]["id"]
    code, shown, said = qts(
        "backtest", "run", *body_of(symbol="ZQLONG", family_id=ours, grid=GRID, **CROSS)
    )
    assert code == 0, said
    assert "WARNING" in said and "note" not in shown
    done = shown["data"]["id"]
    assert n_trials(owner, ours) == n_trials(owner, theirs) == 9
    with main_database.connect() as connection:

        def rows(query: str) -> list[Any]:
            found = [
                connection.execute(text(query), {"id": UUID(one)}).all() for one in (done, of_api)
            ]
            assert found[0] == found[1] != []
            return list(found[0])

        rows(
            "SELECT kind, scope, status, sources, error_code, "
            "request - 'family_id' - 'warnings' FROM jobs WHERE id = :id"
        )
        rows(
            "SELECT params, config, metrics, equity, sources, data_hash "
            "FROM backtest_runs WHERE id = :id"
        )
        rows(
            "SELECT config_hash, sharpe_per_period FROM trials "
            "WHERE run_id = :id ORDER BY config_hash"
        )
    job = ask(owner, "GET", f"/jobs/{done}")["data"]
    assert (job["status"], job["resource_id"]) == ("succeeded", done)

    code, shown, said = qts("audit", "run", done, "--paths", "1000")
    assert code == 0 and "WARNING" in said
    with main_database.connect() as connection:
        query = (
            "SELECT j.kind, j.status, j.sources, a.run_id "
            "FROM audit_reports a JOIN jobs j USING (id)"
        )
        (row,) = connection.execute(text(query)).all()
    assert (row.kind, row.status, row.run_id) == ("audit", "succeeded", UUID(done))
    assert set(row.sources) == {"alpaca", "us_treasury"}


def test_real_data_without_a_family(owner: TestClient, long_market: Engine, qts: Terminal) -> None:
    """No confirmed database is needed, because nothing is stored."""
    done = run(owner, request(family(owner), number(owner, "ZQLONG")))["data"]["id"]
    before = sizes(long_market)
    for words in (
        ("backtest", "run", *body_of(symbol="ZQLONG", **CROSS)),
        ("mc", "run", "--kind", "bootstrap", *body_of(run_id=done, paths=200)),
        ("mc", "run", "--kind", "price", *body_of(symbol="ZQLONG", paths=200)),
    ):
        code, shown, said = qts(*words)
        assert (code, said.count("WARNING: this is made from real market data")) == (0, 1), said
        assert "nothing was stored" in shown["note"].lower()
    assert sizes(long_market) == before


def test_only_on_the_computer_of_the_owner(
    owner: TestClient, long_market: Engine, qts: Terminal, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("RUN_MODE", "hosted")
    code, shown, said = qts("backtest", "run", *body_of(symbol="ZQLONG", **CROSS))
    assert (code, shown) == (1, None) and "RUN_MODE=local" in said


def test_only_into_the_confirmed_database(
    owner: TestClient,
    long_market: Engine,
    qts: Terminal,
    confirm: Callable[[Engine], Path],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    done = run(owner, request(family(owner), number(owner, "ZQLONG")))["data"]["id"]
    body = body_of(symbol="ZQLONG", family_id=family(owner), **CROSS)
    before = sizes(long_market)
    commands = (("backtest", "run", *body), ("audit", "run", done))

    def refused(why: str) -> None:
        for words in commands:
            code, shown, said = qts(*words)
            assert (code, shown) == (1, None) and why in said, said
        assert sizes(long_market) == before

    monkeypatch.setenv("HOME", str(tmp_path / "nobody"))
    refused("run `qts schedule database`")
    config = confirm(long_market)
    good = json.loads(config.read_text())
    for name, why in (
        ("system", "another database"),
        ("volume", "another database"),
        ("database", "another database"),
    ):
        config.write_text(json.dumps(good | {"main": good["main"] | {name: "other"}}))
        refused(why)
    (tmp_path / "docker").write_text("#!/bin/sh\nexit 1\n")
    config.write_text(json.dumps(good))
    refused("it is off")
    monkeypatch.setattr(confirmed, "PORT", "1")
    refused("DATABASE_URL must be a database on 127.0.0.1")


# --- cut off


def left(engine: Engine) -> dict[str, int]:
    found = sizes(engine)
    return {name: found[name] for name in OF_OWNER if name != "strategy_families"}


@pytest.mark.parametrize("how", ["Ctrl+C", "SIGTERM", "cancel", "an error"])
def test_a_cut_leaves_nothing(
    owner: TestClient,
    main_database: Engine,
    qts: Terminal,
    monkeypatch: pytest.MonkeyPatch,
    how: str,
) -> None:
    one = family(owner)
    monkeypatch.setattr(research, "REPORT_SECONDS", 0)
    real, seen = trials.evaluate, []

    def cut(*arguments: Any) -> Any:
        seen.append(1)
        if len(seen) == 3:
            with main_database.connect() as connection:
                query = text("SELECT id FROM jobs WHERE status = 'running'")
                job = connection.execute(query).scalar_one()
            match how:
                case "Ctrl+C":
                    raise KeyboardInterrupt
                case "SIGTERM":
                    os.kill(os.getpid(), signal.SIGTERM)
                case "cancel":
                    ask(owner, "DELETE", f"/jobs/{job}")
                case _:
                    raise RuntimeError
        return real(*arguments)

    monkeypatch.setattr(trials, "evaluate", cut)
    words = ("backtest", "run", *body_of(symbol="ZQLONG", family_id=one, grid=GRID, **CROSS))
    if how == "an error":
        with pytest.raises(RuntimeError):
            qts(*words)
    else:
        code, shown, said = qts(*words)
        assert (code, shown) == (1 if how == "cancel" else 130, None)
        assert "nothing was stored" in said
    assert len(seen) == 3
    assert set(left(main_database).values()) == {0}
    with main_database.connect() as connection:
        status = connection.execute(text("SELECT status FROM jobs")).scalar_one()
    expected = {"cancel": "cancelled", "an error": "failed"}.get(how, "interrupted")
    assert status == expected
    with queue.only_worker(main_database) as free:  # the lock is given back
        assert free


def test_a_command_that_was_killed(owner: TestClient, long_market: Engine) -> None:
    """Without a chance to clean up. The next one who takes the lock ends its job."""
    OwnerWriter(long_market).start_job(UUID(family(owner)), "backtest", {"seconds": 1}, ["alpaca"])
    drain(owner)
    with long_market.connect() as connection:
        assert connection.execute(text("SELECT status FROM jobs")).scalar_one() == "interrupted"


def processes_of(group: int) -> list[str]:
    done = subprocess.run(["ps", "-A", "-o", "pgid=,pid=,command="], capture_output=True, text=True)  # noqa: S607
    return [line for line in done.stdout.splitlines() if line.split()[0] == str(group)]


@pytest.mark.parametrize("sent", [signal.SIGINT, signal.SIGTERM, signal.SIGKILL])
def test_the_other_processes_end_too(
    visitor: TestClient, mixed_database: Engine, sent: signal.Signals
) -> None:
    done = run(visitor, request(family(visitor), number(visitor, "DM01")))["data"]["id"]
    before = sizes(mixed_database)
    words = ["mc", "run", "--demo", "--yes", "--kind", "synthetic", "--processes", "2"]
    command = subprocess.Popen(
        [
            sys.executable,
            "-c",
            "from pipelines.cli import main; raise SystemExit(main())",
            *words,
            *body_of(run_id=done, markets=5000),
        ],
        cwd=ROOT,
        start_new_session=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        until = time.monotonic() + 30
        while sum("spawn_main" in line for line in processes_of(command.pid)) < 2:
            assert time.monotonic() < until and command.poll() is None
            time.sleep(0.1)
        time.sleep(2)  # both are at work
        if sent == signal.SIGINT:
            os.killpg(command.pid, sent)  # as a terminal does it
        else:
            command.send_signal(sent)
        out, said = command.communicate(timeout=20)
        until = time.monotonic() + 10
        while processes_of(command.pid) and time.monotonic() < until:
            time.sleep(0.1)
        assert processes_of(command.pid) == []
        assert out == "" and "Traceback" not in said
        assert command.returncode == (-signal.SIGKILL if sent == signal.SIGKILL else 130)
    finally:
        if processes_of(command.pid):
            os.killpg(command.pid, signal.SIGKILL)
    assert sizes(mixed_database) == before


def test_more_processes_give_the_same(
    visitor: TestClient, mixed_database: Engine, qts: Terminal
) -> None:
    done = run(visitor, request(family(visitor), number(visitor, "DM01")))["data"]["id"]
    words = ("mc", "run", "--demo", "--kind", "synthetic", *body_of(run_id=done, markets=10))
    one, two = (qts(*words, "--processes", number)[1] for number in ("1", "2"))
    assert one == two and one["data"]["result"]["markets"] == 10


# --- next to the worker and `qts purge`


def test_it_waits_for_the_worker_and_takes_nothing_away(
    owner: TestClient, main_database: Engine, qts: Terminal, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(research, "WAIT_SECONDS", 1)
    one, instrument = family(owner), number(owner, "ZQLONG")
    sent = ask(owner, "POST", "/backtests", 202, request(one, instrument))["data"]["job_id"]
    before = left(main_database)
    words = ("backtest", "run", *body_of(symbol="ZQLONG", family_id=one, **CROSS))
    with queue.only_worker(main_database) as mine:
        assert mine and queue.take_next(main_database)
        code, shown, said = qts(*words)
        assert (code, shown) == (1, None)
        assert f"the backtest {sent} still runs" in said
        assert ask(owner, "GET", f"/jobs/{sent}")["data"]["status"] == "running"
        queue.end(main_database, UUID(sent), "failed", "INTERNAL")
        assert "another command, like `qts purge`, still runs" in qts(*words)[2]
    assert left(main_database) == before
    assert qts(*words)[0] == 0


def in_the_middle(monkeypatch: pytest.MonkeyPatch, look: Callable[[], None]) -> None:
    real, seen = trials.evaluate, []

    def watched(*arguments: Any) -> Any:
        if not seen:
            seen.append(1)
            look()
        return real(*arguments)

    monkeypatch.setattr(trials, "evaluate", watched)


def test_a_purge_waits_for_a_command_that_stores(
    owner: TestClient,
    main_database: Engine,
    qts: Terminal,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """And then it empties what that has stored. The worker waits as well."""
    monkeypatch.setattr(jobs_cli, "ROOT", tmp_path)
    codes: list[int] = []
    purge = ["purge", "--source", "alpaca", "--yes"]
    thread = Thread(target=lambda: codes.append(main(purge)), daemon=True)

    def look() -> None:
        with queue.only_worker(main_database) as free:
            assert not free
        thread.start()
        thread.join(1.5)
        assert thread.is_alive()

    in_the_middle(monkeypatch, look)
    body = body_of(symbol="ZQLONG", family_id=family(owner), **CROSS)
    main(["backtest", "run", *body])
    thread.join(30)
    assert codes == [0]
    with main_database.connect() as connection:
        found = connection.execute(text("SELECT equity, purged_at FROM backtest_runs")).one()
    assert found.equity is None and found.purged_at is not None


def test_a_purge_does_not_wait_for_a_command_that_only_prints(
    owner: TestClient,
    long_market: Engine,
    qts: Terminal,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setattr(jobs_cli, "ROOT", tmp_path)
    codes: list[int] = []
    in_the_middle(monkeypatch, lambda: codes.append(main(["purge", "--source", "alpaca", "--yes"])))
    main(["backtest", "run", *body_of(symbol="ZQLONG", **CROSS)])
    assert codes == [0]


# --- the question


def test_a_long_one_is_asked_first(
    visitor: TestClient, mixed_database: Engine, qts: Terminal, monkeypatch: pytest.MonkeyPatch
) -> None:
    asked, words = [], ("backtest", "run", "--demo", *body_of(symbol="DM01", **CROSS))
    answers = ["", "no", "yes"]
    monkeypatch.setattr(research, "_ask", lambda question: asked.append(question) or answers.pop(0))
    assert qts(*words)[0] == 0 and asked == []
    monkeypatch.setattr(research, "LONG_SECONDS", 0)
    assert [qts(*words)[0] for _ in range(3)] == [1, 1, 0]
    assert len(asked) == 3
    code, _, said = qts(*words, "--yes")
    assert (code, len(asked)) == (0, 3) and "Estimated time: " in said


def test_no_limit_of_the_api(visitor: TestClient, mixed_database: Engine, qts: Terminal) -> None:
    """More paths and more values than any request of the API can have."""
    done = run(visitor, request(family(visitor), number(visitor, "DM01")))["data"]["id"]
    mc = ("mc", "run", "--demo", "--kind")
    shown = qts(*mc, "bootstrap", *body_of(run_id=done, paths=10_001))[1]
    assert shown["data"]["result"]["rounds"] == 10_001
    many = {"slow": [100], "fast": [5 + n % 40 for n in range(2001)]}
    code, shown, _ = qts("backtest", "run", "--demo", *body_of(symbol="DM01", grid=many, **CROSS))
    assert (code, len(shown["data"]["configs"])) == (0, 40)


# --- the rule of the imports


def test_only_one_file_may_use_the_services(tmp_path: Path) -> None:
    """The same rule without its exception finds that file, so it would find every other one."""
    rules = (ROOT / "pyproject.toml").read_text()
    contracts = tomllib.loads(rules)["tool"]["importlinter"]["contracts"]
    allowed = [
        one
        for contract in contracts
        for one in contract.get("ignored_imports", ())
        if one.startswith("pipelines") and not one.split("-> ")[1].startswith("app.db")
    ]
    assert allowed and all(one.startswith("pipelines.research ->") for one in allowed)
    config = tmp_path / "pyproject.toml"
    config.write_text(rules.replace('"pipelines.research ->', '"pipelines.other ->'))
    linter = Path(sys.executable).parent / "lint-imports"
    done = subprocess.run(
        [linter, "--no-cache", "--config", config], cwd=ROOT, capture_output=True, text=True
    )
    assert done.returncode == 1
    assert "pipelines.research -> app.services" in done.stdout.replace("\n", " ")
    assert "1 broken" in done.stdout

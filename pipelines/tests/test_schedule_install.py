"""Setting up and removing the timer. launchd, uv and Docker are never really used."""

import json
import plistlib
import signal
import stat
import subprocess
import sys
import threading
import time
from collections.abc import Sequence
from datetime import timedelta
from pathlib import Path

import pytest
from sqlalchemy import Engine

from pipelines.cli import main
from pipelines.schedule import install, run
from pipelines.schedule.install import KEYS, Launchd, Updater, confirm_database, copy_env, plist
from pipelines.schedule.place import LABEL, Place, ScheduleError, read_json, write_json
from pipelines.tests.test_schedule import at, container, fake_docker

URL = "postgresql+psycopg://me:hidden@127.0.0.1:5432/x"
ENV = {
    "DATABASE_URL": URL,
    "ALPACA_API_KEY_ID": "hidden-id",
    "ALPACA_API_SECRET_KEY": "hidden-secret",
    "SEC_CONTACT_EMAIL": "tester@example.invalid",
    "LLM_API_KEY": "hidden-llm",
}


@pytest.fixture
def place(tmp_path: Path) -> Place:
    return Place.of(tmp_path / "home")


# --- keys


def test_only_the_needed_keys_are_copied(place: Place) -> None:
    lines: list[str] = []
    copy_env(place, ENV, lines.append)
    assert set(read_json(place.keys)) == {*ENV, "RUN_MODE"} - {"LLM_API_KEY"}
    assert stat.S_IMODE(place.keys.stat().st_mode) == 0o600
    assert stat.S_IMODE(place.root.stat().st_mode) == 0o700
    shown = "\n".join(lines)
    assert not any(value in shown for value in ENV.values())
    assert "hidden" not in shown


def test_keys_that_are_not_copied(place: Place) -> None:
    for wrong in ({KEYS[0]: ""}, {"RUN_MODE": "hosted"}, {"DATABASE_URL": "x"}):
        with pytest.raises(ScheduleError) as error:
            copy_env(place, ENV | wrong, print)
        assert "hidden" not in str(error.value)
    (place.root.parent / ".git").mkdir(parents=True)
    with pytest.raises(ScheduleError, match="git repository"):
        copy_env(place, ENV, print)
    assert not place.keys.exists()


# --- the main database


def test_the_owner_confirms_the_database(place: Place, database: Engine) -> None:
    url = database.url.render_as_string(hide_password=False)
    write_json(place.keys, {"DATABASE_URL": url})
    ask = fake_docker(container("main-postgres-1", "5432"))
    lines: list[str] = []
    assert not confirm_database(place, "docker", ask, lines.append, lambda _: "yes")
    assert read_json(place.config) == {}
    assert confirm_database(place, "docker", ask, lines.append, lambda _: "main-postgres-1")
    found = read_json(place.config)["main"]
    assert (found["container"], found["volume"]) == ("main-postgres-1", "main_data")
    assert found["database"] == database.url.database
    assert found["system"].isdigit()
    assert "  volume:    main_data" in lines

    for wrong in (fake_docker(), fake_docker(container("x", "5432", ""))):
        with pytest.raises(ScheduleError):
            confirm_database(place, "docker", wrong, print, lambda _: "x")


# --- the code


def git(folder: Path, *arguments: str) -> str:
    identity = ["-c", "user.name=x", "-c", "user.email=x@example.invalid"]
    done = subprocess.run(
        ["/usr/bin/git", *identity, *arguments],
        cwd=folder,
        capture_output=True,
        text=True,
        check=True,
    )
    return done.stdout.strip()


def commit(folder: Path, file: str) -> str:
    path = folder / file
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("x")
    git(folder, "add", ".")
    git(folder, "commit", "-m", f"add {path.name}")
    return git(folder, "rev-parse", "HEAD")


class Update:
    def __init__(self, place: Place, source: Path) -> None:
        self.place, self.source = place, source
        self.lines: list[str] = []
        self.answer = "yes"
        self.broken = False

    def run(self, command: Sequence[str], folder: Path | None) -> str:
        if command[0] == "uv":
            if self.broken:
                self.broken = False
                raise ScheduleError("uv sync failed")
            return ""
        if list(command[1:3]) == ["remote", "get-url"]:
            return str(self.source)
        return install.execute(command, folder)

    def __call__(self, branch: str | None = None) -> bool:
        self.lines.clear()
        updater = Updater(self.place, self.lines.append, lambda _: self.answer, self.run)
        return updater.update(branch, yes=False)

    @property
    def head(self) -> str:
        return git(self.place.app, "rev-parse", "HEAD")


@pytest.fixture
def update(place: Place, tmp_path: Path) -> Update:
    source = tmp_path / "source"
    source.mkdir()
    git(source, "init", "-b", "main")
    commit(source, "one")
    git(source, "switch", "-c", "sprint4-staging")
    commit(source, "db/migrations/versions/first_0001.py")
    return Update(place, source)


def test_update(update: Update) -> None:
    source = update.source
    first = git(source, "rev-parse", "HEAD")
    with pytest.raises(ScheduleError, match="which branch"):
        update()
    assert update("sprint4-staging")
    assert update.head == first
    assert "from: nothing" in update.lines

    second = commit(source, "two")
    update.answer = "no"
    assert not update()
    assert update.head == first
    update.answer = "yes"
    assert update()  # the branch is remembered
    assert update.head == second
    shown = "\n".join(update.lines)
    assert f"from: {first[:7]}" in shown
    assert f"to:   {second[:7]}" in shown
    assert "new migrations: none" in shown

    third = commit(source, "db/migrations/versions/second_0002.py")
    assert update()
    shown = "\n".join(update.lines)
    assert "WARNING: 1 new or changed migrations" in shown
    assert "second_0002.py" in shown
    assert "alembic -c db/alembic.ini upgrade head" in shown

    commit(source, "three")
    update.broken = True
    with pytest.raises(ScheduleError, match="uv sync"):
        update()
    assert update.head == third  # back to the code that worked
    assert read_json(update.place.config)["commit"] == third


def test_other_branches(update: Update) -> None:
    git(update.source, "branch", "sprint5-staging")
    git(update.source, "branch", "feature/x")
    assert update("sprint4-staging")
    assert update("sprint5-staging")
    for wrong in ("feature/x", "sprint5-staging-x", "--upload-pack=x", "sprint6-staging"):
        with pytest.raises(ScheduleError):
            update(wrong)
    assert update("main")
    assert any("are not in main" in line for line in update.lines)
    assert read_json(update.place.config)["branch"] == "main"


def test_no_update_during_a_run(update: Update) -> None:
    with update.place.lock() as free:
        assert free
        with pytest.raises(ScheduleError, match="running now"):
            update("main")


# --- launchd


class FakeLaunchd:
    def __init__(self) -> None:
        self.loaded = False
        self.asked: list[str] = []
        self.old_code = False

    def __call__(self, command: Sequence[str], _: Path | None) -> str:
        if command[-1] == "--help":
            if self.old_code:
                raise ScheduleError("invalid choice")
            return ""
        assert command[0] == "launchctl"
        self.asked.append(command[1])
        if command[1] == "bootstrap":
            self.loaded = True
        elif not self.loaded:
            raise ScheduleError("not loaded")
        elif command[1] == "bootout":
            self.loaded = False
        return ""


@pytest.fixture
def complete(place: Place) -> Place:
    write_json(place.keys, ENV)
    main = {"container": "c", "volume": "v", "database": "d", "system": "1"}
    write_json(place.config, {"branch": "main", "commit": "abc", "main": main})
    place.command.parent.mkdir(parents=True)
    place.command.write_text("")
    return place


def test_install_and_uninstall(complete: Place) -> None:
    launchctl = FakeLaunchd()
    launchd = Launchd(complete, lambda _: None, launchctl, lambda _: None)
    launchd.install()
    launchd.install()  # again, for example after an update
    assert launchctl.loaded
    assert complete.plist.exists()

    launchd.uninstall(everything=False)
    assert not launchctl.loaded
    assert not complete.plist.exists()
    assert not complete.keys.exists()
    assert complete.app.exists()
    launchd.uninstall(everything=True)
    launchd.uninstall(everything=True)  # nothing is there any more
    assert not complete.root.exists()
    assert not complete.logs.exists()
    assert set(launchctl.asked) == {"print", "bootout", "bootstrap"}


def test_install_needs_everything(complete: Place) -> None:
    config = read_json(complete.config)
    launchctl = FakeLaunchd()
    launchd = Launchd(complete, lambda _: None, launchctl, lambda _: None)
    launchctl.old_code = True
    with pytest.raises(ScheduleError, match="no timer yet"):
        launchd.install()
    write_json(complete.config, {"commit": "abc"})
    with pytest.raises(ScheduleError, match="qts schedule database"):
        launchd.install()
    write_json(complete.config, config)
    complete.keys.unlink()
    with pytest.raises(ScheduleError, match="copy-env"):
        launchd.install()
    complete.command.unlink()
    with pytest.raises(ScheduleError, match="update"):
        launchd.install()
    assert not launchctl.asked


def test_the_file_of_launchd(complete: Place) -> None:
    found = plistlib.loads(plist(complete))
    assert found["Label"] == LABEL
    assert found["StartInterval"] == 1800
    times = [(one["Hour"], one["Minute"]) for one in found["StartCalendarInterval"]]
    assert times == [(8, 11), (12, 11), (20, 11)]
    assert "Documents" not in str(found)
    assert not any(value in str(found) for value in ENV.values())


# --- running a job


def child(code: str) -> list[str]:
    return [sys.executable, "-c", code]


def test_only_safe_lines_are_logged(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_API_KEY", "hidden-llm")
    lines: list[str] = []
    code = (
        "import os, sys; print('prices: PARTIAL: 1 of 2 read'); print('AAPL 123.45');"
        "print('btc: ' + str('LLM_API_KEY' in os.environ) + os.environ['ONE'], file=sys.stderr);"
        "raise SystemExit(3)"
    )
    assert run.run_command(child(code), {"ONE": "1"}, tmp_path, 60, lines.append) == 3
    assert sorted(lines) == [
        "1 other lines are not shown. Run the command yourself",
        "btc: False1",
        "prices: PARTIAL: 1 of 2 read",
    ]


def test_a_job_that_hangs_is_stopped(tmp_path: Path) -> None:
    lines: list[str] = []
    begin = time.monotonic()
    code = run.run_command(child("import time; time.sleep(60)"), {}, tmp_path, 0.5, lines.append)
    assert code != 0
    assert time.monotonic() - begin < 10
    assert lines[0].startswith("stopped after")


def test_a_job_is_stopped_with_the_timer(tmp_path: Path) -> None:
    def stop(_number: int, _frame: object) -> None:
        raise SystemExit(143)

    before = signal.signal(signal.SIGALRM, stop)
    marker = tmp_path / "still-there"
    code = f"import time; time.sleep(1.5); open({str(marker)!r}, 'w')"
    signal.setitimer(signal.ITIMER_REAL, 0.5)
    try:
        with pytest.raises(SystemExit):
            run.run_command(child(code), {}, tmp_path, 60, print)
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, before)
    time.sleep(1.5)
    assert not marker.exists()


def test_logs_are_kept_for_30_days(place: Place) -> None:
    log = run.Log(place.logs, lambda: at(8, 11))
    log("one")
    for days in (30, 31):
        day = (at(8) - timedelta(days=days)).date()
        (place.logs / f"{day}.log").write_text("x")
    (place.logs / "launchd.log").write_text("x")
    log.delete_old()
    names = sorted(path.name for path in place.logs.iterdir())
    assert names == ["2026-11-18.log", "2026-12-18.log", "launchd.log"]
    assert (place.logs / "2026-12-18.log").read_text() == "2026-12-18 08:11:00 one\n"


def test_run_once(complete: Place, database: Engine, monkeypatch: pytest.MonkeyPatch) -> None:
    """Without Docker nothing is started, and the state is remembered."""
    told: list[str] = []
    monkeypatch.setattr(run, "show_notification", lambda _, body: told.append(body))
    monkeypatch.setattr(run, "docker", lambda _: fake_docker(running=False))
    before = signal.getsignal(signal.SIGTERM)
    try:
        for _ in range(2):
            assert run.run_once(complete, lambda: at(8, 11)) == 0
        assert len(told) == 1
        assert read_json(complete.state)["off_told"] == "2026-12-18"
        with complete.lock():
            assert run.run_once(complete, lambda: at(12, 11)) == 0
        assert read_json(complete.state)["slot"].startswith("2026-12-18T08:11")
        complete.state.write_text("{")  # broken: it starts again
        assert run.run_once(complete, lambda: at(12, 11)) == 0
        complete.keys.unlink()
        assert run.run_once(complete, lambda: at(20, 11)) == 1
        assert "the keys are missing" in (complete.logs / "2026-12-18.log").read_text()
    finally:
        signal.signal(signal.SIGTERM, before)


def test_the_commands_of_the_world(
    complete: Place, database: Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    write_json(
        complete.keys,
        ENV | {"DATABASE_URL": database.url.render_as_string(hide_password=False)},
    )
    asked = []

    def record(command: Sequence[str], values: dict[str, str], *_: object) -> int:
        asked.append([*command[1:], "LLM_API_KEY" in values])
        return 0

    monkeypatch.setattr(run, "run_command", record)
    monkeypatch.setattr(run, "awake", lambda: threading.Lock())
    world = run.make_world(complete, lambda _: None, lambda: at(8, 11))
    assert world.run("daily") == 0
    assert asked == [["daily", "--scheduled", True]]
    with world.connect() as connection:
        assert connection.exec_driver_sql("SELECT 1").scalar_one() == 1


# --- the command line


def test_commands(
    place: Place, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(Path, "home", lambda: place.root.parents[2])
    for name, value in ENV.items():
        monkeypatch.setenv(name, value)
    monkeypatch.delenv("RUN_MODE", raising=False)
    assert main(["schedule", "install"]) == 1
    assert "qts schedule update" in capsys.readouterr().err
    assert main(["schedule", "copy-env"]) == 0
    assert "hidden" not in capsys.readouterr().out
    assert json.loads(place.keys.read_text())["RUN_MODE"] == "local"
    monkeypatch.setattr(sys, "platform", "linux")
    assert main(["schedule", "install"]) == 1
    assert "only for macOS" in capsys.readouterr().err


def test_status_command(
    place: Place,
    database: Engine,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(Path, "home", lambda: place.root.parents[2])
    monkeypatch.delenv("DATABASE_URL", raising=False)
    assert main(["status"]) == 1
    monkeypatch.setenv("DATABASE_URL", database.url.render_as_string(hide_password=False))
    assert main(["status"]) == 0
    assert "prices (alpaca)           never" in capsys.readouterr().out
    monkeypatch.setenv("DATABASE_URL", "postgresql+psycopg://x:hidden@127.0.0.1:1/x")
    assert main(["status"]) == 1
    shown = capsys.readouterr()
    assert "not open" in shown.err
    assert "hidden" not in shown.err

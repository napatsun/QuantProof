"""With a fake `docker` that writes down what it is asked to do."""

import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "with_test_database.py"
FAKE = """#!/bin/sh
echo "$*" >> "$DOCKER_LOG"
case "$1 $2" in
  "info "*) exit "${DOCKER_INFO:-0}" ;;
  "compose config") echo postgres:from-compose ;;
  "run "*) exit "${DOCKER_RUN:-0}" ;;
  "port "*) echo 127.0.0.1:54321 ;;
esac
"""
SHOW = "import os; print(os.environ['TEST_DATABASE_URL'])"


class Docker:
    def __init__(self, folder: Path) -> None:
        self.log = folder / "log"
        self.log.touch()
        (folder / "docker").write_text(FAKE)
        (folder / "docker").chmod(0o755)
        self.env = {"PATH": f"{folder}:/usr/bin:/bin", "DOCKER_LOG": str(self.log)}

    def start(self, code: str, **env: str) -> subprocess.Popen[str]:
        return subprocess.Popen(
            [sys.executable, str(SCRIPT), sys.executable, "-c", code],
            env=self.env | env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            start_new_session=True,
        )

    def calls(self) -> list[str]:
        return self.log.read_text().splitlines()

    def check_only_its_own_container_was_removed(self) -> None:
        (run,) = [call for call in self.calls() if call.startswith("run ")]
        name = run.split("--name ")[1].split()[0]
        assert name.startswith("qts-test-")
        assert "--volume" not in run
        assert run.endswith(" postgres:from-compose")
        assert [call for call in self.calls() if call.startswith("rm ")] == [
            f"rm --force --volumes {name}"
        ]
        assert not any(call.startswith(("stop", "volume", "compose down")) for call in self.calls())


@pytest.fixture
def docker(tmp_path: Path) -> Docker:
    return Docker(tmp_path)


def test_existing_database_is_used(docker: Docker) -> None:
    process = docker.start(SHOW, TEST_DATABASE_URL="postgresql://given")
    assert process.communicate()[0] == "postgresql://given\n"
    assert docker.calls() == []


@pytest.mark.parametrize("code", [0, 3])
def test_temporary_database(docker: Docker, code: int) -> None:
    process = docker.start(f"{SHOW}; raise SystemExit({code})")
    out, _ = process.communicate()
    assert process.returncode == code
    assert "@127.0.0.1:54321/postgres" in out
    docker.check_only_its_own_container_was_removed()


@pytest.mark.parametrize("number", [signal.SIGINT, signal.SIGTERM])
def test_stopped(docker: Docker, tmp_path: Path, number: signal.Signals) -> None:
    ready = tmp_path / "ready"
    process = docker.start(f"import time; open({str(ready)!r}, 'w'); time.sleep(60)")
    deadline = time.monotonic() + 20
    while not ready.exists():
        assert time.monotonic() < deadline
        time.sleep(0.02)
    os.killpg(process.pid, number)  # like Ctrl+C in a terminal
    process.communicate(timeout=20)
    assert process.returncode == 128 + number
    docker.check_only_its_own_container_was_removed()


def test_container_that_does_not_start(docker: Docker) -> None:
    process = docker.start(SHOW, DOCKER_RUN="1")
    out, err = process.communicate()
    assert process.returncode == 1
    assert "docker run failed" in err
    assert "postgresql" not in out
    docker.check_only_its_own_container_was_removed()


def test_docker_is_not_running_or_not_installed(docker: Docker, tmp_path: Path) -> None:
    process = docker.start(SHOW, DOCKER_INFO="1")
    _, err = process.communicate()
    assert process.returncode == 1
    assert "Docker is not running. Start Docker Desktop" in err
    assert docker.calls() == ["info"]

    (tmp_path / "empty").mkdir()
    process = docker.start(SHOW, PATH=str(tmp_path / "empty"))
    _, err = process.communicate()
    assert process.returncode == 1
    assert "Docker is not installed. Start Docker" in err

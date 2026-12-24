"""Run a command with TEST_DATABASE_URL set. `make test` runs pytest with it.

If the variable is set already, as in CI, it is used as it is. Otherwise a temporary Postgres is
started for the command: a random name and port, the data in memory, and removed at the end, also
after a failure or Ctrl+C. No other container and no volume is touched.
"""

import os
import secrets
import signal
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
NAME = "TEST_DATABASE_URL"
START_SECONDS = 90
STOP_SIGNALS = (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)
HELP = f"Start Docker Desktop and try again, or set {NAME} to a Postgres for tests"


class SetupError(Exception):
    """The message is shown to the user."""


class Interrupted(BaseException):
    """A signal asked this script to stop."""

    def __init__(self, number: int) -> None:
        self.number = number


def docker(*arguments: str) -> str:
    """Runs in its own session, so Ctrl+C cannot stop it halfway."""
    result = subprocess.run(
        ["docker", *arguments], cwd=ROOT, capture_output=True, text=True, start_new_session=True
    )
    if result.returncode != 0:
        raise SetupError(f"docker {arguments[0]} failed: {result.stderr.strip()}")
    return result.stdout.strip()


def require_docker() -> None:
    try:
        docker("info")
    except FileNotFoundError:
        raise SetupError(f"Docker is not installed. {HELP}") from None
    except SetupError:
        raise SetupError(f"Docker is not running. {HELP}") from None


def start(name: str) -> str:
    """Start the Postgres of compose.yaml and return its address."""
    image = docker("compose", "config", "--images", "postgres")
    try:
        docker("image", "inspect", image)
    except SetupError:
        print(f"[test] downloading {image}", flush=True)
        docker("pull", "--quiet", image)
    password = secrets.token_hex(16)
    # A stop signal waits until the container exists. It could not be removed before that.
    signal.pthread_sigmask(signal.SIG_BLOCK, STOP_SIGNALS)
    try:
        docker(
            *("run", "--detach", "--name", name, "--publish", "127.0.0.1::5432"),
            *("--tmpfs", "/var/lib/postgresql", "--env", f"POSTGRES_PASSWORD={password}", image),
        )
    finally:
        signal.pthread_sigmask(signal.SIG_UNBLOCK, STOP_SIGNALS)
    port = docker("port", name, "5432/tcp").splitlines()[0].rpartition(":")[2]
    deadline = time.monotonic() + START_SECONDS
    # Over TCP: the temporary server used during first-time setup has no TCP port.
    ready = ["docker", "exec", name, "pg_isready", "-h", "127.0.0.1", "-U", "postgres"]
    while subprocess.run(ready, capture_output=True, start_new_session=True).returncode != 0:
        if time.monotonic() > deadline:
            raise SetupError(f"Postgres was not ready after {START_SECONDS} seconds")
        time.sleep(0.2)
    return f"postgresql+psycopg://postgres:{password}@127.0.0.1:{port}/postgres"


def remove(name: str) -> None:
    """Only the container of this run, with what was stored in it."""
    result = subprocess.run(
        ["docker", "rm", "--force", "--volumes", name],
        capture_output=True,
        text=True,
        start_new_session=True,
    )
    if result.returncode != 0:
        print(f"[test] could not remove {name}: {result.stderr.strip()}", file=sys.stderr)


def run(command: list[str], env: dict[str, str]) -> int:
    process = subprocess.Popen(command, env=env)
    try:
        return process.wait()
    except Interrupted as stop:
        # Ctrl+C reached the command too. Other signals did not.
        if stop.number != signal.SIGINT:
            process.terminate()
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
        raise


def ignore_signals() -> None:
    """A second Ctrl+C must not stop the cleanup."""
    for number in STOP_SIGNALS:
        signal.signal(number, signal.SIG_IGN)


def main(command: list[str]) -> int:
    if os.environ.get(NAME):
        return run(command, dict(os.environ))

    def stop(number: int, _frame: object) -> None:
        ignore_signals()
        raise Interrupted(number)

    for number in STOP_SIGNALS:
        signal.signal(number, stop)
    name = f"qts-test-{secrets.token_hex(6)}"
    try:
        require_docker()
        try:
            print(f"[test] temporary Postgres: {name}", flush=True)
            return run(command, {**os.environ, NAME: start(name)})
        finally:
            ignore_signals()
            remove(name)
    except SetupError as error:
        print(f"[test] FAILED: {error}", file=sys.stderr)
        return 1
    except Interrupted as stopped:
        return 128 + stopped.number


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

"""Start the local system in the order of spec 02, section 8. Run it with `make dev`."""

import os
import shutil
import signal
import socket
import subprocess
import sys
import time
from collections.abc import Mapping
from pathlib import Path

from dotenv import dotenv_values
from setup_env import setup_env
from sqlalchemy.engine import make_url
from sqlalchemy.exc import ArgumentError

ROOT = Path(__file__).resolve().parent.parent
HOST = "127.0.0.1"
DATABASE_PORT, API_PORT, WEB_PORT = 5432, 8000, 3000
SERVICES = {
    "API": [
        *("uvicorn", "app.main:create_app", "--factory", "--host", HOST, "--port", str(API_PORT)),
    ],
    # The host and port are set in apps/web/package.json.
    "web": ["pnpm", "--dir", "apps/web", "run", "dev"],
}

MIGRATE = ["alembic", "-c", "db/alembic.ini", "upgrade", "head"]
BUILD_DEMO = ["qts", "demo", "build", "--seed", "42", "--if-needed"]

# The variables marked "web" in spec 02, section 9. The web process gets nothing else from .env.
WEB_VARIABLES = (
    "RUN_MODE",
    "API_JWT_SECRET",
    "AUTH_SECRET",
    "AUTH_GITHUB_ID",
    "AUTH_GITHUB_SECRET",
    "OWNER_GITHUB_ID",
    "NEXT_PUBLIC_API_URL",
    "VISITOR_TICKET_SECRET",
    "VISITOR_HASH_SECRET",
)
# What programs need from the shell to run at all.
SYSTEM_VARIABLES = ("PATH", "HOME", "USER", "TMPDIR", "TERM", "LANG", "LC_ALL", "LC_CTYPE")


class DevError(Exception):
    """A step failed. The message is shown to the user."""


def say(message: str) -> None:
    print(f"[dev] {message}", flush=True)


def require_free_port(port: int, purpose: str) -> None:
    with socket.socket() as probe:
        probe.settimeout(1)
        in_use = probe.connect_ex((HOST, port)) == 0
    if in_use:
        raise DevError(
            f"port {port} ({purpose}) is already in use. "
            f"See what uses it with: lsof -nP -iTCP:{port} -sTCP:LISTEN"
        )


def start_database() -> None:
    if shutil.which("docker") is None:
        raise DevError("Docker is not installed")
    if subprocess.run(["docker", "info"], capture_output=True).returncode != 0:
        raise DevError("Docker is not running. Start Docker Desktop and try again")

    running = subprocess.run(
        ["docker", "compose", "ps", "--quiet", "--status", "running", "postgres"],
        capture_output=True,
        text=True,
    )
    if running.returncode != 0:
        raise DevError(f"docker compose failed: {running.stderr.strip()}")
    if not running.stdout.strip():
        require_free_port(DATABASE_PORT, "Postgres")

    command = ["docker", "compose", "up", "--detach", "--wait", "--wait-timeout", "90", "postgres"]
    if subprocess.run(command).returncode != 0:
        raise DevError("Postgres did not become healthy. See: docker compose logs postgres")


def require_local_database(url: str) -> None:
    """Steps 3 and 4 write, so they must not reach any other machine. Never prints the URL."""
    try:
        parsed = make_url(url)
    except ArgumentError, ValueError:
        raise DevError("DATABASE_URL in .env is empty or not a valid address") from None
    # In the query, these would replace the host that is checked here.
    redirected = {"host", "hostaddr", "service"} & parsed.query.keys()
    if parsed.host not in ("127.0.0.1", "localhost", "::1") or redirected:
        raise DevError(
            "DATABASE_URL in .env is not on this machine. `make dev` changes the database, so it "
            "only accepts 127.0.0.1, localhost or ::1. See .env.example"
        )


def run_step(command: list[str], env: Mapping[str, str], failure: str) -> None:
    code = subprocess.run(command, env=env).returncode
    if code != 0:
        raise DevError(f"{failure} (exit code {code}), see above. The web was not started")


def service_environments(env_file: Path, shell: Mapping[str, str]) -> dict[str, dict[str, str]]:
    """The environment of each service. Values in .env win over the shell, for both services."""
    values = {k: v for k, v in dotenv_values(env_file, interpolate=False).items() if v is not None}
    system = {name: shell[name] for name in SYSTEM_VARIABLES if name in shell}
    web = {name: values[name] for name in WEB_VARIABLES if name in values}
    return {"API": {**shell, **values}, "web": system | web}


def stop(processes: dict[str, subprocess.Popen[bytes]]) -> None:
    """Stop every service with all of its child processes."""
    for sig, seconds in ((signal.SIGTERM, 10), (signal.SIGKILL, 5)):
        for process in processes.values():
            try:
                os.killpg(process.pid, sig)
            except ProcessLookupError, PermissionError:  # the group is already gone
                continue
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            if all(process.poll() is not None for process in processes.values()):
                break
            time.sleep(0.1)


def run_services() -> None:
    """Run the API and web until Ctrl+C, or until one of them stops."""
    stopping = False

    def request_stop(_signal: int, _frame: object) -> None:
        nonlocal stopping
        stopping = True

    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, request_stop)

    environments = service_environments(ROOT / ".env", os.environ)
    processes: dict[str, subprocess.Popen[bytes]] = {}
    try:
        for name, command in SERVICES.items():
            # Own process group: Ctrl+C reaches only this script, which then stops both.
            processes[name] = subprocess.Popen(
                command, env=environments[name], start_new_session=True
            )
        say(f"API: http://{HOST}:{API_PORT}  web: http://{HOST}:{WEB_PORT}  (Ctrl+C to stop)")
        while not stopping:
            for name, process in processes.items():
                if process.poll() is not None:
                    raise DevError(f"{name} stopped with exit code {process.returncode}, see above")
            time.sleep(0.2)
    finally:
        stop(processes)
    say("API and web stopped. Postgres is still running, stop it with: docker compose stop")


def main() -> int:
    os.chdir(ROOT)
    try:
        require_free_port(API_PORT, "API")
        require_free_port(WEB_PORT, "web")
        say("1/5 .env")
        setup_env(ROOT)
        env = service_environments(ROOT / ".env", os.environ)["API"]
        require_local_database(env.get("DATABASE_URL", ""))
        say("2/5 Postgres")
        start_database()
        say("3/5 migration")
        run_step(MIGRATE, env, "the migration failed")
        say("4/5 demo data")
        run_step(BUILD_DEMO, env, "the demo data could not be built")
        say("5/5 API and web")
        run_services()
    except (DevError, OSError) as error:
        print(f"[dev] FAILED: {error}", file=sys.stderr, flush=True)
        return 1
    except KeyboardInterrupt:  # Ctrl+C before the API and web were started
        say("cancelled")
        return 130
    return 0


if __name__ == "__main__":
    sys.exit(main())

import json
import re
import secrets
import subprocess
import sys
from pathlib import Path

import dev
import pytest
from dev import (
    SYSTEM_VARIABLES,
    WEB_VARIABLES,
    DevError,
    require_local_database,
    service_environments,
)
from dotenv import dotenv_values

REPO = Path(__file__).resolve().parents[2]


def names_seen_by_a_process(env: dict[str, str], value: str) -> tuple[set[str], bool]:
    """Start a real process and return its variable names, and whether it can see value."""
    code = (
        "import json, os, sys; value = sys.stdin.read(); "
        "print(json.dumps([list(os.environ), value in str(dict(os.environ))]))"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], env=env, input=value, capture_output=True, text=True
    )
    names, visible = json.loads(result.stdout)
    return set(names), visible


def test_web_gets_only_its_own_variables(tmp_path: Path) -> None:
    # Random and never compared directly, so a failing test cannot print it.
    fake_key = secrets.token_hex(16)
    env_file = tmp_path / ".env"
    example = (REPO / ".env.example").read_text()
    env_file.write_text(example.replace("LLM_API_KEY=", f"LLM_API_KEY={fake_key}"))
    shell = {
        "PATH": "/usr/bin:/bin",
        "HOME": str(tmp_path),
        "LLM_API_KEY": fake_key,
        "SOME_EXPORTED_TOKEN": fake_key,
        "AUTH_SECRET": fake_key,  # a web variable, but it must come from .env
    }
    environments = service_environments(env_file, shell)

    names, visible = names_seen_by_a_process(environments["web"], fake_key)
    names -= {"__CF_USER_TEXT_ENCODING"}  # added by macOS to every process
    assert names >= {"PATH", "HOME", *WEB_VARIABLES}
    assert names <= {*SYSTEM_VARIABLES, *WEB_VARIABLES}
    assert not visible

    names, visible = names_seen_by_a_process(environments["API"], fake_key)
    assert {"LLM_API_KEY", "DATABASE_URL"} <= names
    assert visible


def test_web_variables_match_the_spec() -> None:
    spec = (REPO / "docs/specs/02-architecture.md").read_text()
    section = spec.split("\n## 9.")[1].split("\n## 10.")[0]
    marked: set[str] = set()
    for line in section.splitlines():
        cells = [cell.strip() for cell in line.split("|")]
        if len(cells) > 2 and "web" in cells[2].split(", "):
            marked.update(re.findall(r"`([A-Z_]+)`", cells[1]))
    assert marked == set(WEB_VARIABLES)


LOCAL = "postgresql+psycopg://user:not-shown@127.0.0.1:5432/x"


@pytest.mark.parametrize("host", ["127.0.0.1:5432", "localhost", "[::1]:5432"])
def test_database_on_this_machine(host: str) -> None:
    require_local_database(LOCAL.replace("127.0.0.1:5432", host))


def test_example_file_is_accepted() -> None:
    require_local_database(dotenv_values(REPO / ".env.example")["DATABASE_URL"] or "")


@pytest.mark.parametrize(
    "url",
    [
        LOCAL.replace("127.0.0.1", "db.example.com"),
        LOCAL.replace("127.0.0.1", "127.0.0.1.example.com"),
        LOCAL.replace("127.0.0.1:5432", ""),
        LOCAL + "?host=db.example.com",
        LOCAL + "?hostaddr=203.0.113.1",
        LOCAL + "?service=other",
        "not-shown",
        "postgresql://user:not-shown@127.0.0.1:port/x",
        "",
    ],
)
def test_database_elsewhere_is_refused(url: str) -> None:
    with pytest.raises(DevError) as error:
        require_local_database(url)
    assert "DATABASE_URL in .env" in str(error.value)
    assert "not-shown" not in str(error.value)


@pytest.fixture
def steps(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> list[str]:
    """What `make dev` starts, without starting it."""
    started: list[str] = []
    (tmp_path / ".env").write_text(f"DATABASE_URL={LOCAL}\n")
    monkeypatch.setattr(dev, "ROOT", tmp_path)
    monkeypatch.setattr(dev, "require_free_port", lambda *_: None)
    monkeypatch.setattr(dev, "setup_env", lambda _: None)
    monkeypatch.setattr(dev, "start_database", lambda: started.append("database"))
    monkeypatch.setattr(dev, "run_services", lambda: started.append("services"))

    def run(command: list[str], env: dict[str, str]) -> subprocess.CompletedProcess[bytes]:
        assert env["DATABASE_URL"] == LOCAL
        started.append(command[0])
        return subprocess.CompletedProcess(command, int(command[0] in failing))

    failing: set[str] = set()
    monkeypatch.setattr("dev.subprocess.run", run)
    monkeypatch.setattr(dev, "failing", failing, raising=False)
    monkeypatch.chdir(tmp_path)
    return started


def test_steps_in_order(steps: list[str]) -> None:
    assert dev.main() == 0
    assert steps == ["database", "alembic", "qts", "services"]


@pytest.mark.parametrize(("step", "reason"), [("alembic", "migration"), ("qts", "demo data")])
def test_failed_step_does_not_open_the_web(
    steps: list[str], capsys: pytest.CaptureFixture[str], step: str, reason: str
) -> None:
    dev.failing.add(step)  # type: ignore[attr-defined]
    assert dev.main() == 1
    assert steps[-1] == step
    assert reason in capsys.readouterr().err


def test_other_database_is_never_reached(steps: list[str], tmp_path: Path) -> None:
    (tmp_path / ".env").write_text(f"DATABASE_URL={LOCAL.replace('127.0.0.1', 'example.com')}\n")
    assert dev.main() == 1
    assert steps == []

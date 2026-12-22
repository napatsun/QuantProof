import shutil
import stat
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
NAMES = ("API_JWT_SECRET", "AUTH_SECRET")


@pytest.fixture
def root(tmp_path: Path) -> Path:
    shutil.copy(REPO / ".env.example", tmp_path)
    return tmp_path


def run(root: Path) -> str:
    result = subprocess.run(
        [sys.executable, REPO / "scripts/setup_env.py", "--root", root],
        capture_output=True,
        text=True,
        check=True,
    )
    return result.stdout + result.stderr


def values(root: Path) -> dict[str, str]:
    lines = (root / ".env").read_text().splitlines()
    return dict(line.split("=", 1) for line in lines if "=" in line and not line.startswith("#"))


def test_creates_private_file_with_random_secrets(root: Path) -> None:
    output = run(root)
    env = values(root)
    for name in NAMES:
        assert len(bytes.fromhex(env[name])) >= 32
        assert env[name] not in output
    assert env["API_JWT_SECRET"] != env["AUTH_SECRET"]
    assert env["VISITOR_TICKET_SECRET"] == env["LLM_API_KEY"] == ""
    assert stat.S_IMODE((root / ".env").stat().st_mode) == 0o600
    assert sorted(p.name for p in root.iterdir()) == [".env", ".env.example"]


def test_second_run_leaves_the_file_identical(root: Path) -> None:
    run(root)
    before = (root / ".env").read_bytes()
    output = run(root)
    assert (root / ".env").read_bytes() == before
    assert not any(value in output for value in (values(root)[name] for name in NAMES))


def test_keeps_existing_values_even_when_short(root: Path) -> None:
    (root / ".env").write_bytes(b"# mine\r\nAPI_JWT_SECRET=short\r\nOTHER= a \r\nAUTH_SECRET=\r\n")
    output = run(root)
    content = (root / ".env").read_bytes()
    assert content.startswith(b"# mine\r\nAPI_JWT_SECRET=short\r\nOTHER= a \r\nAUTH_SECRET=")
    assert len(values(root)["AUTH_SECRET"]) == 64
    assert "short" not in output


def test_a_later_value_for_the_same_name_is_kept(root: Path) -> None:
    text = "API_JWT_SECRET=\nAPI_JWT_SECRET=mine\nAUTH_SECRET='mine too'\n"
    (root / ".env").write_text(text)
    run(root)
    assert (root / ".env").read_text() == text


@pytest.mark.parametrize("line", ['AUTH_SECRET=""', "AUTH_SECRET=  # to do", "export AUTH_SECRET="])
def test_other_ways_to_write_empty(root: Path, line: str) -> None:
    (root / ".env").write_text(f"API_JWT_SECRET=mine\n{line}\n")
    run(root)
    key, value = (root / ".env").read_text().splitlines()[1].split("=")
    assert key == line.split("=")[0]
    assert len(value) == 64


def test_adds_a_secret_that_is_not_listed(root: Path) -> None:
    (root / ".env").write_text("API_JWT_SECRET=mine")
    run(root)
    assert values(root)["API_JWT_SECRET"] == "mine"
    assert len(values(root)["AUTH_SECRET"]) == 64


def test_makes_an_existing_file_private(root: Path) -> None:
    run(root)
    (root / ".env").chmod(0o644)
    run(root)
    assert stat.S_IMODE((root / ".env").stat().st_mode) == 0o600

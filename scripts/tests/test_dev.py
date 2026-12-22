import json
import re
import secrets
import subprocess
import sys
from pathlib import Path

from dev import SYSTEM_VARIABLES, WEB_VARIABLES, service_environments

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

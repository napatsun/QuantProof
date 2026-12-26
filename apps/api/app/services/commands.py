"""The command that does the same without limits (spec 02, section 6; 05, section 2)."""

import json
import shlex
from collections.abc import Mapping
from typing import Any

PROGRAM = ("uv", "run", "--env-file", ".env", "qts")
"""As in README.md: from the folder of the repository, also without an active environment."""


def command(*words: str, is_demo: bool) -> str:
    """One line for a shell. `shlex.join` puts `shlex.quote` around every word that needs it."""
    return shlex.join([*PROGRAM, *words, *(["--demo"] if is_demo else [])])


def json_words(body: Mapping[str, Any]) -> tuple[str, str]:
    """The body of a request, without the fields that nobody sent."""
    return "--json", json.dumps(body, ensure_ascii=False, separators=(",", ":"), allow_nan=False)

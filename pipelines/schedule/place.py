"""Where the timer keeps its things: outside of ~/Documents and of every git repository."""

import json
import os
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

LABEL = "local.quanttouchstone.schedule"


class ScheduleError(Exception):
    """The text is for the owner, and has no key and no value of the data."""


@dataclass(frozen=True)
class Place:
    root: Path
    logs: Path
    agents: Path

    @classmethod
    def of(cls, home: Path) -> Place:
        return cls(
            home / ".local/share/quanttouchstone",
            home / "Library/Logs/quanttouchstone",
            home / "Library/LaunchAgents",
        )

    @property
    def app(self) -> Path:
        """A clone that only `qts schedule update` changes."""
        return self.root / "app"

    @property
    def command(self) -> Path:
        return self.app / ".venv/bin/qts"

    @property
    def keys(self) -> Path:
        return self.root / "env.json"

    @property
    def config(self) -> Path:
        """What the owner chose: the branch, the commit and the main database."""
        return self.root / "schedule.json"

    @property
    def state(self) -> Path:
        """What the timer remembers between two runs."""
        return self.root / "state.json"

    @property
    def plist(self) -> Path:
        return self.agents / f"{LABEL}.plist"

    @contextmanager
    def lock(self) -> Iterator[bool]:
        """False if a run or an update is going on."""
        import fcntl  # not on Windows, where the rest of `qts` must work

        self.root.mkdir(parents=True, exist_ok=True, mode=0o700)
        with (self.root / "lock").open("w") as file:
            try:
                fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                yield False
                return
            yield True


def read_json(path: Path) -> dict[str, Any]:
    """Empty if there is no such file."""
    try:
        found = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    except ValueError:
        raise ScheduleError(f"{path.name} cannot be read") from None
    if not isinstance(found, dict):
        raise ScheduleError(f"{path.name} cannot be read")
    return found


def write_json(path: Path, content: dict[str, Any]) -> None:
    """In one step, and only for the owner (mode 600)."""
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)  # 600
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as file:
            json.dump(content, file, indent=2, ensure_ascii=False)
        os.replace(temporary, path)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise

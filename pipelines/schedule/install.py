"""Set up, update and remove the timer. Only the owner runs these."""

import os
import plistlib
import re
import shutil
import subprocess
import time
from collections.abc import Callable, Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from sqlalchemy import create_engine
from sqlalchemy.exc import SQLAlchemyError

from pipelines.schedule.database import (
    ROOT,
    Docker,
    Main,
    as_json,
    identity,
    load_main,
    local_address,
    on_port,
)
from pipelines.schedule.place import LABEL, Place, ScheduleError, read_json, write_json
from pipelines.schedule.tick import SLOTS

BRANCH = re.compile(r"main|sprint[0-9]+-staging")
"""Only code that was merged. A new sprint needs no change here."""
KEYS = ("ALPACA_API_KEY_ID", "ALPACA_API_SECRET_KEY")
NAMES = ("RUN_MODE", "DATABASE_URL", *KEYS, "SEC_CONTACT_EMAIL")
"""What the jobs need. No key of an AI is copied, so the timer cannot call one."""
EVERY = 30 * 60
MIGRATIONS = "db/migrations/versions"
TOOLS = "/usr/local/bin:/opt/homebrew/bin:/usr/bin:/bin:/usr/sbin:/sbin"

type Say = Callable[[str], None]
type Ask = Callable[[str], str]


def execute(command: Sequence[str], folder: Path | None = None) -> str:
    """The output. Raises ScheduleError with the text of the program if it fails."""
    # The environment of this checkout must not be used for the other one.
    env = {k: v for k, v in os.environ.items() if k not in ("VIRTUAL_ENV", *NAMES)}
    try:
        done = subprocess.run(  # noqa: S603 - git, uv and launchctl
            command, cwd=folder, env=env, capture_output=True, text=True
        )
    except OSError:
        raise ScheduleError(f"{command[0]} is not installed") from None
    if done.returncode != 0:
        raise ScheduleError(f"{' '.join(command[:2])} failed: {done.stderr.strip()}")
    return done.stdout.strip()


@dataclass(frozen=True)
class Updater:
    place: Place
    say: Say
    ask: Ask
    run: Callable[[Sequence[str], Path | None], str] = execute

    def update(self, branch: str | None, *, yes: bool) -> bool:
        """Move the code of the timer to the newest commit of a branch. False if not wanted."""
        config = read_json(self.place.config)
        branch = branch or config.get("branch")
        if not branch:
            raise ScheduleError("say which branch the first time: --branch sprint4-staging")
        if not BRANCH.fullmatch(branch):
            raise ScheduleError("only main or a branch like sprint4-staging can be used")
        with self.place.lock() as free:
            if not free:
                raise ScheduleError("the timer is running now, try again in some minutes")
            return self._update(config, branch, yes)

    def _update(self, config: dict[str, Any], branch: str, yes: bool) -> bool:
        app, old = self.place.app, config.get("commit")
        if not (app / ".git").exists():
            address = self.run(["git", "remote", "get-url", "origin"], ROOT)
            self.run(["git", "clone", "--quiet", "--no-checkout", address, str(app)], None)
            old = None
        self._git("fetch", "--quiet", "--prune", "origin")
        new = self._git("rev-parse", "--verify", f"origin/{branch}^{{commit}}")
        self.say(f"branch: {config.get('branch', 'none')} -> {branch}")
        self.say(f"from: {self._title(old) if old else 'nothing'}")
        self.say(f"to:   {self._title(new)}")
        if old:
            count = self._git("rev-list", "--count", f"{old}..{new}")
            back = self._git("rev-list", "--count", f"{new}..{old}")
            self.say(f"new commits: {count}")
            if back != "0":
                self.say(f"WARNING: {back} commits that are used now are not in {branch}")
            changed = self._git("diff", "--name-only", old, new, "--", MIGRATIONS)
            self._say_migrations(changed.splitlines(), branch)
        else:
            self.say("The timer never changes the tables. If they are older than this code:")
            self._say_command(branch)
        if not yes and self.ask("Type yes to use this code: ").strip() != "yes":
            self.say("nothing was changed")
            return False
        self._install(new, old)
        write_json(self.place.config, config | {"branch": branch, "commit": new})
        self.say("the code of the timer is updated")
        return True

    def _install(self, new: str, old: str | None) -> None:
        packages = ["uv", "sync", "--locked", "--all-packages", "--no-dev", "--quiet"]
        self._git("checkout", "--quiet", "--detach", new)
        try:
            self.run(packages, self.place.app)
        except ScheduleError:
            if old:  # the old code with the old packages
                self._git("checkout", "--quiet", "--detach", old)
                self.run(packages, self.place.app)
            raise

    def _git(self, *arguments: str) -> str:
        return self.run(["git", *arguments], self.place.app)

    def _title(self, commit: str) -> str:
        return self._git("log", "-1", "--format=%h %cs %s", commit)

    def _say_migrations(self, files: Sequence[str], branch: str) -> None:
        if not files:
            self.say("new migrations: none")
            return
        self.say(f"WARNING: {len(files)} new or changed migrations:")
        for file in files:
            self.say(f"  {Path(file).name}")
        self.say("The timer stops until the tables have the same version. Run this yourself:")
        self._say_command(branch)

    def _say_command(self, branch: str) -> None:
        self.say(f"  git switch {branch} && git pull    (in your own checkout)")
        self.say("  uv run --env-file .env alembic -c db/alembic.ini upgrade head")


def copy_env(place: Place, env: Mapping[str, str], say: Say) -> None:
    """Copy the few values that the jobs need. Only the names are shown."""
    values = {name: env.get(name, "").strip() for name in NAMES}
    missing = [name for name in KEYS if not values[name]]
    if missing:
        raise ScheduleError(f"{' and '.join(missing)} is empty")
    if (values["RUN_MODE"] or "local") != "local":
        raise ScheduleError("RUN_MODE must be local")
    values["RUN_MODE"] = "local"
    values["DATABASE_URL"] = local_address(values["DATABASE_URL"])
    place.root.mkdir(parents=True, exist_ok=True, mode=0o700)
    if _in_git(place.root):
        raise ScheduleError(f"{place.root} is in a git repository, so no key is written there")
    write_json(place.keys, {name: value for name, value in values.items() if value})
    say(f"written to {place.keys}, only you can read it:")
    for name, value in values.items():
        say(f"  {name}: {'copied' if value else 'empty'}")


def _in_git(folder: Path) -> bool:
    return any((parent / ".git").exists() for parent in (folder, *folder.parents))


def confirm_database(place: Place, program: str, ask_docker: Docker, say: Say, ask: Ask) -> bool:
    """Show what has port 5432 now, and remember it if the owner says that it is the one."""
    url = read_json(place.keys).get("DATABASE_URL")
    if not url:
        raise ScheduleError("run `qts schedule copy-env` first")
    found = on_port(ask_docker)
    if found is None:
        raise ScheduleError(
            "no running container has port 5432: open Docker and the database first"
        )
    if not found.volume:
        raise ScheduleError(f"container {found.name} keeps its data in no volume")
    engine = create_engine(url, connect_args={"connect_timeout": 5})
    say("this container has port 5432 now:")
    say(f"  container: {found.name}")
    say(f"  volume:    {found.volume}")
    say(f"  folder:    {found.folder or 'unknown'}")
    say(f"  database:  {engine.url.database}")
    if "worktrees" in Path(found.folder).parts:
        say("WARNING: this folder is a worktree, so this may not be your main database")
    if ask("Type the name of the container if this is your main database: ").strip() != found.name:
        say("nothing was changed")
        return False
    try:
        with engine.connect() as connection:
            database, system = identity(connection)
    except SQLAlchemyError:
        raise ScheduleError("the database does not answer") from None
    finally:
        engine.dispose()
    main = Main(found.name, found.volume, database, system)
    config = read_json(place.config)
    write_json(place.config, config | {"main": as_json(main), "docker": program})
    say("remembered. The timer only writes to this database")
    return True


def plist(place: Place) -> bytes:
    content = {
        "Label": LABEL,
        "ProgramArguments": [str(place.command), "schedule", "run"],
        "WorkingDirectory": str(place.app),
        "StartCalendarInterval": [{"Hour": at.hour, "Minute": at.minute} for at in SLOTS],
        "StartInterval": EVERY,
        "EnvironmentVariables": {"PATH": TOOLS},
        "StandardOutPath": str(place.logs / "launchd.log"),
        "StandardErrorPath": str(place.logs / "launchd.log"),
        "ExitTimeOut": 30,
        "Umask": 0o077,
    }
    return plistlib.dumps(content)


@dataclass(frozen=True)
class Launchd:
    place: Place
    say: Say
    run: Callable[[Sequence[str], Path | None], str] = execute
    sleep: Callable[[float], None] = time.sleep

    @property
    def domain(self) -> str:
        return f"gui/{os.getuid()}"

    def is_loaded(self) -> bool:
        try:
            self.run(["launchctl", "print", f"{self.domain}/{LABEL}"], None)
        except ScheduleError:
            return False
        return True

    def install(self) -> None:
        place = self.place
        config, values = read_json(place.config), read_json(place.keys)
        if not (config.get("commit") and place.command.exists()):
            raise ScheduleError("the code is missing: run `qts schedule update` first")
        if not all(values.get(name) for name in ("DATABASE_URL", *KEYS)):
            raise ScheduleError("the keys are missing: run `qts schedule copy-env` first")
        load_main(config)
        try:  # an older commit, from before there was a timer
            self.run([str(place.command), "schedule", "run", "--help"], place.app)
        except ScheduleError:
            raise ScheduleError(
                f"the code of {config.get('branch')} has no timer yet: merge it, "
                "then run `qts schedule update`"
            ) from None
        self._unload()
        place.logs.mkdir(parents=True, exist_ok=True, mode=0o700)
        place.agents.mkdir(parents=True, exist_ok=True)
        place.plist.write_bytes(plist(place))
        self.run(["launchctl", "bootstrap", self.domain, str(place.plist)], None)
        self.say("installed. It looks every 30 minutes, and at 08:11, 12:11 and 20:11")

    def uninstall(self, *, everything: bool) -> None:
        """No database, container or volume is touched."""
        place = self.place
        self._unload()
        place.plist.unlink(missing_ok=True)
        place.keys.unlink(missing_ok=True)
        self.say("removed: the job in launchd, its file, and the copy of the keys")
        if everything:
            for folder in (place.app, place.logs):
                if folder.exists():
                    shutil.rmtree(folder)
            for file in (place.config, place.state, place.root / "lock"):
                file.unlink(missing_ok=True)
            if place.root.exists() and not any(place.root.iterdir()):
                place.root.rmdir()
            self.say("removed: the code of the timer, its settings and its logs")
        else:
            self.say(f"still there: {place.root} and {place.logs}. Remove them with --all")
        self.say("the database was not touched")

    def _unload(self) -> None:
        if not self.is_loaded():
            return
        with suppress(ScheduleError):  # it can say "in progress" while a job is stopping
            self.run(["launchctl", "bootout", f"{self.domain}/{LABEL}"], None)
        for _ in range(80):
            if not self.is_loaded():
                return
            self.sleep(0.5)
        raise ScheduleError("launchd still has the job, try again")

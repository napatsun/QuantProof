"""`qts purge`: delete what we have of a source that is not used any more (spec 04, section 7).

The database first, in one transaction. Then the files, the trial database, and a VACUUM, because
a deleted row stays on the disk until then. At the end everything is counted again.

No job of the API runs meanwhile, and no command of `qts` that stores a result. One that has read
the prices before would store its daily values after all of them were deleted.
"""

import json
import os
import stat
import subprocess
from collections import Counter
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path

from app.db.queue import no_worker
from sqlalchemy import Connection, Engine, text

from pipelines.jobs import trial
from pipelines.jobs._runs import ERRORS, EXIT_CODES, FAILED, PARTIAL, JobError, explain

SOURCES = ("alpaca", "finnhub")
KNOWN = (*SOURCES, "sec_edgar", "sec", "us_treasury", "yfinance", "gemini")
"""Whose folders in data/raw/ we know, also those of the spikes, for example `sec_spike`."""
WITH_TRIAL = "alpaca"  # `qts trial` reads nothing else that must be deleted
MANIFEST = "manifest.json"
IGNORED = frozenset({".DS_Store", ".gitkeep"})
WAIT = "30s"  # for a lock of another program, before VACUUM gives up
JOB_SECONDS = 60
"""For the job that the API or `qts` does now. Without its end, nothing is deleted."""

type Say = Callable[[str], None]

BY_SOURCE = (
    *("prices_daily", "quotes_latest", "corporate_events", "data_gaps", "fundamentals"),
    "news_items",
)
"""A row is from one source."""

_DEMO_ITEM = "EXISTS (SELECT 1 FROM instruments i WHERE i.id = t.{} AND i.is_demo)"
DERIVED = {
    "indicators_latest": _DEMO_ITEM.format("instrument_id"),
    "valuations_latest": _DEMO_ITEM.format("instrument_id"),
    "sentiment_daily": "t.is_demo",
    "pair_scans": f"{_DEMO_ITEM.format('y_id')} AND {_DEMO_ITEM.format('x_id')}",
    "alert_events": (
        "EXISTS (SELECT 1 FROM alerts a JOIN instruments i ON i.id = a.instrument_id "
        "WHERE a.id = t.alert_id AND i.is_demo)"
    ),
}
"""Calculated rows, with what makes one a demo row. They are deleted if the source is one of
theirs, or if it is not known what they are from and they are not of the demo."""

_DEMO_RUN = (
    "cardinality(t.instrument_ids) > 0 AND NOT EXISTS (SELECT 1 FROM unnest(t.instrument_ids) n "
    "LEFT JOIN instruments i ON i.id = n WHERE i.is_demo IS NOT TRUE)"
)
EMPTIED = {
    "backtest_runs": (
        _DEMO_RUN,
        "(t.equity IS NOT NULL OR t.purged_at IS NULL)",
        "equity = NULL, purged_at = coalesce(purged_at, now())",
    ),
    # The target of a simulation of prices is a price too. A job has it from the start, so it
    # goes in every status. One that still waits then ends without a result.
    "jobs": (
        "t.scope = 'demo'",
        "(t.result IS NOT NULL OR jsonb_exists(t.request, 'target_price'))",
        "result = NULL, request = request - 'target_price'",
    ),
}
"""Rows that others refer to: the demo rows, what is still to do, and how to empty them."""

KEPT = {
    "instruments": "names from Wikipedia or written by us",
    "universes": "written by us",
    "universe_members": "from Wikipedia",
    "rates_daily": "from the US Treasury",
    "fx_daily": "from the ECB and the Fed",
    "share_approvals": "decisions about reports of the SEC, append-only",
    "strategy_families": "written by the owner, and `trials` needs it",
    "trials": "append-only, and it has no price",
    "audit_reports": "only summary values",
    "forward_tracks": "which runs the owner follows",
    "forward_signals": "append-only, and it has no price",
    "users": "the owner",
    "watchlists": "of the owner",
    "watchlist_items": "of the owner",
    "portfolios": "of the owner",
    "holdings": "of the owner",
    "alerts": "settings of the owner",
    "news_analyses": "only of demo news",
    "ingest_runs": "status, counts and days of the runs",
    "llm_usage_daily": "counts",
    "llm_checks": "tests with made-up data",
    "visitor_daily": "counts",
    "usage_counters": "counts",
    "alembic_version": "the version of the tables",
}
"""Every other table, with the reason. A test fails if a new table is in none of these."""

TABLES = (*BY_SOURCE, *DERIVED, *EMPTIED)


@dataclass
class Files:
    """Files below the folders of the spec. No link is followed."""

    to_delete: list[Path] = field(default_factory=list)
    unknown: Counter[Path] = field(default_factory=Counter)
    """How many files there are in each folder that does not say its sources."""
    links: list[Path] = field(default_factory=list)


def purge(
    engine: Engine,
    connection: Connection,
    url: str,
    root: Path,
    source: str,
    say: Say,
    ask: Callable[[str], str] | None,
    *,
    dry_run: bool,
) -> int:
    """The exit code. Without `ask` there is no question."""
    if source not in SOURCES:
        raise JobError(f"{source} is not a source that can be deleted")
    rows, files = count(connection, source), find(root, source)
    connection.commit()
    trial_state = trial.state(url) if source == WITH_TRIAL else None
    say(f"rows of {source}:")
    for table, number in rows.items():
        say(f"  {table}: {number:,}{' (emptied, the row stays)' if table in EMPTIED else ''}")
    say(f"files of {source}: {len(files.to_delete):,}")
    for folder, number in sorted(Counter(path.parent for path in files.to_delete).items()):
        say(f"  {_short(folder, root)}: {number:,}")
    if source == WITH_TRIAL:
        say(f"trial database: {_TRIAL[trial_state]}")
    left = _say_left(files, root, say) or trial_state is False
    if dry_run:
        _say_by_hand(root, source, say)
        say("dry run: nothing was deleted")
        return EXIT_CODES[PARTIAL] if left else 0
    if ask and ask(f"Type {source} to delete all of this, it cannot be undone: ") != source:
        say("nothing was deleted")
        return EXIT_CODES[FAILED]

    say(f"if a job runs now, this waits for its end, at most {JOB_SECONDS} seconds")
    with no_worker(engine, JOB_SECONDS) as free:
        if not free:
            raise JobError(
                "nothing was deleted, because a job still runs. Cancel it, or stop `make dev` or "
                "the other `qts` command, and run this again"
            )
        problems = []
        delete(connection, source)
        connection.commit()
        problems += remove(files, root)
        if trial_state:
            with _noted(problems, "the trial database"):
                trial.drop(url)
        with _noted(problems, "VACUUM: stop `make dev` and run this again"):
            _vacuum(engine)

        problems += [
            f"{table} still has {number:,} rows"
            for table, number in count(connection, source).items()
            if number
        ]
        connection.commit()
        files = find(root, source)
        if files.to_delete:
            problems.append(f"{len(files.to_delete):,} files are still there")
        if source == WITH_TRIAL and trial.state(url):
            problems.append("the trial database is still there")
        left = _say_left(files, root, say) or left
        _say_by_hand(root, source, say)
        for problem in problems:
            say(f"PROBLEM: {problem}")
        say(f"purge {source}: {'FAILED' if problems else 'PARTIAL' if left else 'SUCCEEDED'}")
        return EXIT_CODES[FAILED if problems else PARTIAL] if problems or left else 0


# --- The database


def count(connection: Connection, source: str) -> dict[str, int]:
    return {
        table: connection.execute(
            text(f"SELECT count(*) FROM {table} t WHERE {_which(table)}"),  # noqa: S608
            {"source": source},
        ).scalar_one()
        for table in TABLES
    }


def delete(connection: Connection, source: str) -> None:
    for table in TABLES:
        change = f"DELETE FROM {table} t"  # noqa: S608 - only constants of this file
        if table in EMPTIED:
            change = f"UPDATE {table} t SET {EMPTIED[table][2]}"  # noqa: S608
        connection.execute(text(f"{change} WHERE {_which(table)}"), {"source": source})


def _which(table: str) -> str:
    if table in BY_SOURCE:
        return "t.source = :source"
    demo = DERIVED[table] if table in DERIVED else EMPTIED[table][0]
    more = f" AND {EMPTIED[table][1]}" if table in EMPTIED else ""
    return f"(:source = ANY(t.sources) OR (t.sources = '{{}}' AND NOT ({demo}))){more}"


def _vacuum(engine: Engine) -> None:
    """Also after a run that stopped before it, so not only for tables that had rows now."""
    with engine.connect().execution_options(isolation_level="AUTOCOMMIT") as connection:
        connection.execute(text(f"SET lock_timeout = '{WAIT}'"))
        try:
            for table in TABLES:
                connection.execute(text(f"VACUUM FULL {table}"))
        finally:
            connection.execute(text("RESET lock_timeout"))


# --- Files


def find(root: Path, source: str) -> Files:
    found = Files()
    raw = root / "data/raw"
    if _is_folder(root, raw, found):
        for name in sorted(os.listdir(raw)):
            path = raw / name
            if _is_of(name, source):
                if _is_folder(root, path, found):
                    found.to_delete += [file for file, _ in _walk(path, found)]
            elif stat.S_ISREG(path.lstat().st_mode):
                if name not in IGNORED:
                    found.unknown[raw] += 1  # a folder has the name of its source, a file has none
            elif not any(_is_of(name, known) for known in KNOWN):
                _by_manifest(root, path, source, found)
    for top in (root / "data/snapshots", root / "data/private"):
        _by_manifest(root, top, source, found)
    return found


def _is_of(folder: str, source: str) -> bool:
    """`alpaca` and `alpaca_spike` are of alpaca, `alpacas` is not."""
    return folder == source or folder.startswith(f"{source}_")


def _by_manifest(root: Path, folder: Path, source: str, found: Files) -> None:
    if _is_folder(root, folder, found):
        for file, sources in _walk(folder, found):
            if source in sources:
                found.to_delete.append(file)
            elif not sources and file.name not in IGNORED:
                found.unknown[file.parent] += 1


def _is_folder(root: Path, path: Path, found: Files) -> bool:
    """A real folder. A link on the way to it would lead out of the folders of the spec."""
    place = root
    for part in path.relative_to(root).parts:
        place = place / part
        try:
            mode = place.lstat().st_mode
        except FileNotFoundError:
            return False
        if stat.S_ISLNK(mode):
            if place not in found.links:
                found.links.append(place)
            return False
        if not stat.S_ISDIR(mode):
            return False
    return True


def _walk(
    folder: Path, found: Files, above: frozenset[str] = frozenset()
) -> Iterator[tuple[Path, frozenset[str]]]:
    """Every file with its sources: those of the manifest that is nearest above it."""
    with os.scandir(folder) as entries:
        inside = sorted(entries, key=lambda entry: entry.name)
    if any(entry.name == MANIFEST for entry in inside):
        above = _sources(folder / MANIFEST)
    for entry in inside:
        path = Path(entry.path)
        if entry.is_symlink():
            found.links.append(path)
        elif entry.is_dir(follow_symlinks=False):
            yield from _walk(path, found, above)
        else:
            yield path, above


def _sources(manifest: Path) -> frozenset[str]:
    """Nothing, if the file does not say it clearly."""
    try:
        if not stat.S_ISREG(manifest.lstat().st_mode):
            return frozenset()
        content = json.loads(manifest.read_text(encoding="utf-8"))
    except OSError, ValueError, RecursionError:
        return frozenset()
    sources = content.get("sources") if isinstance(content, dict) else None
    if not isinstance(sources, list):
        return frozenset()
    names = [name.strip().lower() if isinstance(name, str) else "" for name in sources]
    return frozenset(names) if all(names) else frozenset()


def remove(files: Files, root: Path) -> list[str]:
    """Delete these files, and the folders that are empty after it. Returns what went wrong.

    The manifests are the last, and only if nothing failed: without them, a second run would not
    know any more what the files that are left are from.
    """
    failed = 0
    folders = set()
    for path in sorted(files.to_delete, key=lambda path: path.name == MANIFEST):
        if failed and path.name == MANIFEST:
            continue
        try:
            # Again just before: a folder could have become a link while the owner was reading.
            if not _is_folder(root, path.parent, Files()):
                raise OSError
            path.unlink()  # of a link, only the link itself
            folders.add(path.parent)
        except OSError:
            failed += 1
    tops = {root / "data/raw", root / "data/snapshots", root / "data/private"}
    for folder in sorted(folders, key=lambda path: len(path.parts), reverse=True):
        while folder not in tops:
            try:
                folder.rmdir()
            except OSError:  # not empty
                break
            folder = folder.parent
    return [f"{failed:,} files could not be deleted"] if failed else []


# --- What it says

_TRIAL = {None: "none", True: "will be deleted", False: "NOT made by qts trial, it stays"}


def _say_left(files: Files, root: Path, say: Say) -> bool:
    """What is not deleted because it is not known if it must be."""
    if files.unknown:
        say(f"files that do not say their source, NOT deleted: {files.unknown.total():,}")
        for folder, number in sorted(files.unknown.items()):
            say(f"  {_short(folder, root)}: {number:,}")
        say(f'  what to do: put a {MANIFEST} with {{"sources": ["..."]}} in the folder and run')
        say("  this again, or delete the files yourself")
    if files.links:
        say(f"links, NOT followed and NOT deleted: {len(files.links):,}")
        for path in files.links:
            say(f"  {_short(path, root)}")
        say("  what to do: look where they lead, and delete there what is of the source")
    return bool(files.unknown or files.links)


def _say_by_hand(root: Path, source: str, say: Say) -> None:
    say("this command cannot delete these, do it yourself:")
    say(f"  - the key of {source}: on its website and in .env, or the data is read again")
    say("  - the copy of that key for the timer: qts schedule uninstall, or copy-env again")
    say("  - files in data/raw of the timer: ~/.local/share/quanttouchstone/app/data/raw")
    say("  - emails with details that were sent already")
    say("  - backups of this computer, for example Time Machine")
    backups = root / "backups"
    if number := sum(len(names) for _, _, names in os.walk(backups)):
        say(f"  - {number:,} files in backups/: `qts backup` has no market data, others may")
    if others := _other_worktrees(root):
        say(f"  - files in {others} other worktrees of this repository: run it there too")


def _other_worktrees(root: Path) -> int:
    try:
        done = subprocess.run(
            ["git", "worktree", "list", "--porcelain"],  # noqa: S607
            cwd=root,
            capture_output=True,
            text=True,
        )
    except OSError:
        return 0
    lines = done.stdout.splitlines() if done.returncode == 0 else []
    return max(0, sum(line.startswith("worktree ") for line in lines) - 1)


def _short(path: Path, root: Path) -> str:
    return str(path.relative_to(root))


@contextmanager
def _noted(problems: list[str], what: str) -> Iterator[None]:
    """The other steps still run after an error, and the owner sees it at the end."""
    try:
        yield
    except ERRORS as error:
        problems.append(f"{what}: {explain(error)}")

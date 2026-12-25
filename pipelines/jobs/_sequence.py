"""Several steps after each other, each with its own time limit (spec 10, sections 5 and 6)."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass

from sqlalchemy import Connection, Engine

from pipelines.jobs._limits import TimeLimitError, time_limit
from pipelines.jobs._runs import ERRORS, EXIT_CODES, FAILED, explain, one_at_a_time

SECONDS_FOR_LOCK = 10  # the server needs a moment to end a session that was closed


@dataclass(frozen=True)
class Step:
    name: str
    work: Callable[[Connection], int]
    """Says in one line how it went, and returns the exit code."""
    minutes: float
    advice: str = ""
    """What the owner can do after a timeout."""


def run_steps(engine: Engine, steps: Sequence[Step], say: Callable[[str], None]) -> list[int]:
    """The exit code of every step. One that fails or takes too long does not stop the others.

    After a timeout the session is closed, so that nothing of the step is left in it, and the next
    step gets a new one with the lock. Raises JobError if another ingest has the lock at the start.
    """
    codes: list[int] = []
    while len(codes) < len(steps):
        try:
            with one_at_a_time(engine, SECONDS_FOR_LOCK if codes else 0) as connection:
                good = True
                while good and len(codes) < len(steps):
                    code, good = _run(connection, steps[len(codes)], say)
                    codes.append(code)
        except ERRORS as error:
            if not codes:
                raise
            for step in steps[len(codes) :]:
                say(f"{step.name}: FAILED: {explain(error)}")
                codes.append(EXIT_CODES[FAILED])
    return codes


def _run(connection: Connection, step: Step, say: Callable[[str], None]) -> tuple[int, bool]:
    """The exit code, and if the session can be used for the next step."""
    try:
        with time_limit(step.minutes * 60, step.advice) as limit:
            code = step.work(connection)
    except TimeLimitError as error:
        say(f"{step.name}: FAILED: {error}")
        code = EXIT_CODES[FAILED]
    except Exception as error:  # a mistake in one step must not stop the others
        say(f"{step.name}: FAILED: {explain(error)}")
        return EXIT_CODES[FAILED], False
    return code, not (limit.over or connection.invalidated or connection.closed)

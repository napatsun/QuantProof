"""A time limit for a step, so that a source that hangs does not use the time of the others."""

import signal
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass

from pipelines.jobs._runs import JobError


class TimeLimitError(JobError, KeyboardInterrupt):
    """The step took too long.

    Also a KeyboardInterrupt, because that is what makes psycopg cancel the query that is running
    in the server. After any other error the connection could not even roll back.
    """


@dataclass
class Limit:
    over: bool = False


@contextmanager
def time_limit(seconds: float, advice: str = "") -> Iterator[Limit]:
    """Raise TimeLimitError in the block after this time. Only in the main thread.

    Windows has no such signal. There the limit is that of the Task Scheduler.
    """
    limit = Limit()
    if not hasattr(signal, "SIGALRM"):
        yield limit
        return

    def stop(_number: int, _frame: object) -> None:
        limit.over = True
        raise TimeLimitError(f"timeout after {seconds / 60:g} minutes{advice}")

    before = signal.signal(signal.SIGALRM, stop)
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        yield limit
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, before)

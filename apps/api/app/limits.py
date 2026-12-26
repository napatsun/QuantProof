"""How often each caller may ask in one minute (spec 05, section 8).

The counts are in memory and start again with the server. There is one process.
"""

import math
import time
from collections import Counter
from collections.abc import Callable, Mapping
from threading import Lock

from app.errors import RATE_LIMITED, ApiError

MINUTE = 60
READ_DEMO, READ_DEMO_ALL, READ_OWNER = 60, 300, 300
JOBS_DEMO, JOBS_OWNER = 5, 30
CHECKS_DEMO, CHECKS_OWNER = 5, 30  # of Trade Check


class Limiter:
    def __init__(self, clock: Callable[[], float] = time.monotonic) -> None:
        self._clock = clock
        self._lock = Lock()
        self._minute = -1
        self._used: Counter[str] = Counter()

    def use(self, limits: Mapping[str, int]) -> None:
        """Count one request under every name, or under none of them if one is full."""
        with self._lock:
            now = self._clock()
            minute = int(now // MINUTE)
            if minute != self._minute:  # also forgets the callers of the minute before
                self._minute = minute
                self._used.clear()
            full = [limit for name, limit in limits.items() if self._used[name] >= limit]
            if full:
                wait = max(1, math.ceil((minute + 1) * MINUTE - now))
                raise ApiError(
                    RATE_LIMITED,
                    {"per_minute": min(full), "retry_after_seconds": wait},
                    {"Retry-After": str(wait)},
                )
            self._used.update(limits.keys())

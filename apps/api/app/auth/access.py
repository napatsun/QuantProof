"""Who is asking, and which data they may see (spec 05, section 1).

Every route under /api/v1 names one of DEMO_AND_OWNER and OWNER_ONLY in its own `dependencies`.
A test walks all routes and fails for one that does not.
"""

from collections.abc import Iterator
from dataclasses import dataclass
from datetime import datetime
from typing import Annotated, Literal
from uuid import UUID

from fastapi import Depends, Header, Request

from app.db.engine import get_engine
from app.db.jobs import DemoWriter, OwnerWriter, Writer
from app.db.read import Reader
from app.errors import BAD_REQUEST, UNAUTHENTICATED, ApiError
from app.limits import (
    CHECKS_DEMO,
    CHECKS_OWNER,
    JOBS_DEMO,
    JOBS_OWNER,
    READ_DEMO,
    READ_DEMO_ALL,
    READ_OWNER,
    Limiter,
)
from app.startup import is_hosted


@dataclass(frozen=True)
class Caller:
    role: Literal["demo", "owner"]
    session: str | None = None
    """Of the demo. None: the browser did not send one."""

    @property
    def is_demo(self) -> bool:
        return self.role != "owner"


def current_caller(
    request: Request,
    x_demo_session: Annotated[
        str | None, Header(description="A random UUID of the browser. Only counted, never logged.")
    ] = None,
) -> Caller:
    """Without a token: the demo.

    Until the login of issue #25, no token can be checked, so every one of them is refused, a good
    one too. It must never become the demo. There is no switch: tests replace this function.
    """
    if "authorization" in request.headers:
        raise ApiError(UNAUTHENTICATED)
    if x_demo_session is None:
        return Caller("demo")
    try:
        return Caller("demo", str(UUID(x_demo_session)))
    except ValueError:
        raise ApiError(BAD_REQUEST, {"header": "X-Demo-Session", "expected": "uuid"}) from None


CurrentCaller = Annotated[Caller, Depends(current_caller)]


def _count_read(request: Request, caller: Caller) -> None:
    limiter: Limiter = request.app.state.limiter
    if caller.is_demo:
        # Callers without a session share one count.
        limiter.use({f"demo {caller.session or '-'}": READ_DEMO, "demo": READ_DEMO_ALL})
    else:
        limiter.use({"owner": READ_OWNER})


def allow_demo(request: Request, caller: CurrentCaller) -> None:
    _count_read(request, caller)


def require_owner(request: Request, caller: CurrentCaller) -> None:
    if caller.is_demo:
        raise ApiError(UNAUTHENTICATED)
    _count_read(request, caller)


DEMO_AND_OWNER = Depends(allow_demo)
OWNER_ONLY = Depends(require_owner)


def need_session(caller: CurrentCaller) -> None:
    """For what belongs to one visitor. Without a session it would belong to all of them."""
    if caller.is_demo and caller.session is None:
        raise ApiError(BAD_REQUEST, {"header": "X-Demo-Session", "expected": "uuid"})


def may_write(caller: CurrentCaller) -> None:
    """In `hosted`, a visitor needs a ticket to write (spec 05, section 1). Phase D brings it."""
    if caller.is_demo and is_hosted():
        raise ApiError(UNAUTHENTICATED)
    need_session(caller)


def count_job(request: Request, caller: CurrentCaller) -> None:
    _count_work(request, caller, "job", JOBS_DEMO, JOBS_OWNER)


def count_check(request: Request, caller: CurrentCaller) -> None:
    """Trade Check stores nothing, but it is work, so a visitor in `hosted` needs a ticket."""
    _count_work(request, caller, "check", CHECKS_DEMO, CHECKS_OWNER)


def _count_work(request: Request, caller: Caller, name: str, demo: int, owner: int) -> None:
    may_write(caller)
    limiter: Limiter = request.app.state.limiter
    if caller.is_demo:
        limiter.use({f"{name} demo {caller.session}": demo})
    else:
        limiter.use({f"{name} owner": owner})


# In addition to one of the two above.
WITH_SESSION = Depends(need_session)
WRITES = Depends(may_write)
CREATES_JOB = Depends(count_job)
CHECKS_TRADES = Depends(count_check)


def current_time() -> datetime:
    """In the time zone of this computer, like the timer."""
    return datetime.now().astimezone()


Now = Annotated[datetime, Depends(current_time)]


def open_reader(caller: CurrentCaller) -> Iterator[Reader]:
    """The only way from a route to the data: what it reads depends on the caller."""
    with get_engine().connect() as connection:
        yield Reader(connection, is_demo=caller.is_demo, session=caller.session)


Data = Annotated[Reader, Depends(open_reader)]


def writer_of(caller: CurrentCaller) -> Writer:
    """The only way from a route to a change. A visitor gets a writer that knows only `jobs`."""
    if not caller.is_demo:
        return OwnerWriter(get_engine())
    may_write(caller)
    return DemoWriter(get_engine(), caller.session or "")


def owner_writer(caller: CurrentCaller) -> OwnerWriter:
    if caller.is_demo:
        raise ApiError(UNAUTHENTICATED)
    return OwnerWriter(get_engine())


Changes = Annotated[Writer, Depends(writer_of)]
OwnerChanges = Annotated[OwnerWriter, Depends(owner_writer)]

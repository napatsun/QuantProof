from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Query, Request

from app.auth.access import CREATES_JOB, DEMO_AND_OWNER, WITH_SESSION, Changes, Data, Now
from app.db.jobs import SENSITIVITY, WALK_FORWARD
from app.errors import (
    CONFLICT,
    INSUFFICIENT_DATA,
    LIMIT_EXCEEDED,
    NOT_FOUND,
    QUEUE_FULL,
    RATE_LIMITED,
    RF_REQUIRED,
    VALIDATION,
)
from app.schemas import Envelope, NoBody, NoQuery, errors
from app.services import audits, checks, requests, runs
from app.services.audits import AuditRequest
from app.services.checks import CheckShown, SensitivityResult, WalkForwardResult
from app.services.requests import BacktestRequest, Preview, Queued
from app.services.runs import RunDetail, RunList, RunsQuery
from app.worker import Worker

router = APIRouter(prefix="/backtests", tags=["quant"])
ABOUT_A_RUN = errors(
    *(NOT_FOUND, CONFLICT, INSUFFICIENT_DATA, LIMIT_EXCEEDED, VALIDATION),
    *(RATE_LIMITED, QUEUE_FULL),
)
REFUSED = errors(*(NOT_FOUND, CONFLICT, INSUFFICIENT_DATA, LIMIT_EXCEEDED, RF_REQUIRED, VALIDATION))


@router.get("", dependencies=[DEMO_AND_OWNER], responses=errors(NOT_FOUND))
def get_backtests(query: Annotated[RunsQuery, Query()], data: Data) -> Envelope[RunList]:
    """The finished runs of a family, newest first and without `equity`."""
    return runs.list_runs(data, query)


@router.post(
    "",
    status_code=202,
    dependencies=[DEMO_AND_OWNER, CREATES_JOB],
    responses={**REFUSED, **errors(RATE_LIMITED, QUEUE_FULL)},
)
def run_backtest(
    body: BacktestRequest,
    _: Annotated[NoQuery, Query()],
    request: Request,
    data: Data,
    changes: Changes,
    now: Now,
) -> Envelope[Queued]:
    """Put a run in the queue. Every set of parameters counts as a trial when it is finished."""
    return _started(request, requests.submit(data, changes, body, now))


def _started(request: Request, answer: Envelope[Queued]) -> Envelope[Queued]:
    worker: Worker = request.app.state.worker
    worker.wake()
    return answer


@router.post("/preview", dependencies=[DEMO_AND_OWNER, WITH_SESSION], responses=REFUSED)
def preview_backtest(
    body: BacktestRequest, _: Annotated[NoQuery, Query()], data: Data, now: Now
) -> Envelope[Preview]:
    """The same checks and the same count as a real run, but nothing is written."""
    return requests.preview(data, body, now)


@router.get("/{run_id}", dependencies=[DEMO_AND_OWNER], responses=errors(NOT_FOUND))
def get_backtest(run_id: UUID, _: Annotated[NoQuery, Query()], data: Data) -> Envelope[RunDetail]:
    """One run with its metrics, the result of each config and the line of its value."""
    return runs.show_run(data, run_id)


@router.post(
    "/{run_id}/walk-forward",
    status_code=202,
    dependencies=[DEMO_AND_OWNER, CREATES_JOB],
    responses=ABOUT_A_RUN,
)
def run_walk_forward(
    run_id: UUID,
    _: Annotated[NoQuery, Query()],
    request: Request,
    data: Data,
    changes: Changes,
    body: NoBody | None = None,
) -> Envelope[Queued]:
    """Choose a config of the family on 504 days, use it on the next 126, and repeat. No trial."""
    return _started(request, checks.submit(data, changes, run_id, WALK_FORWARD))


@router.get("/{run_id}/walk-forward", dependencies=[DEMO_AND_OWNER], responses=errors(NOT_FOUND))
def get_walk_forward(
    run_id: UUID, _: Annotated[NoQuery, Query()], data: Data
) -> Envelope[CheckShown[WalkForwardResult]]:
    """The last one that succeeded. A run without one is a 404 with the reason `never_run`."""
    return checks.show_walk_forward(data, run_id)


@router.post(
    "/{run_id}/sensitivity",
    status_code=202,
    dependencies=[DEMO_AND_OWNER, CREATES_JOB],
    responses=ABOUT_A_RUN,
)
def run_sensitivity(
    run_id: UUID,
    _: Annotated[NoQuery, Query()],
    request: Request,
    data: Data,
    changes: Changes,
    body: NoBody | None = None,
) -> Envelope[Queued]:
    """How the neighbours do. They count as trials only if one of them is run later."""
    return _started(request, checks.submit(data, changes, run_id, SENSITIVITY))


@router.get("/{run_id}/sensitivity", dependencies=[DEMO_AND_OWNER], responses=errors(NOT_FOUND))
def get_sensitivity(
    run_id: UUID, _: Annotated[NoQuery, Query()], data: Data
) -> Envelope[CheckShown[SensitivityResult]]:
    """The last one that succeeded. A run without one is a 404 with the reason `never_run`."""
    return checks.show_sensitivity(data, run_id)


@router.post(
    "/{run_id}/audit",
    status_code=202,
    dependencies=[DEMO_AND_OWNER, CREATES_JOB],
    responses=ABOUT_A_RUN,
)
def run_audit(
    run_id: UUID,
    _: Annotated[NoQuery, Query()],
    request: Request,
    data: Data,
    changes: Changes,
    body: AuditRequest | None = None,
) -> Envelope[Queued]:
    """All eight gates, with N of the family when the job starts."""
    return _started(request, audits.submit(data, changes, run_id, body))

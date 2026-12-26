from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Query, Request

from app.auth.access import CREATES_JOB, DEMO_AND_OWNER, WITH_SESSION, Changes, Data, Now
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
from app.schemas import Envelope, NoQuery, errors
from app.services import requests, runs
from app.services.requests import BacktestRequest, Preview, Queued
from app.services.runs import RunDetail, RunList, RunsQuery
from app.worker import Worker

router = APIRouter(prefix="/backtests", tags=["quant"])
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
    answer = requests.submit(data, changes, body, now)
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

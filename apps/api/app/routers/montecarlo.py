from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Query, Request

from app.auth.access import CREATES_JOB, DEMO_AND_OWNER, Changes, Data, Now
from app.db.jobs import BOOTSTRAP, COST_STRESS, PERMUTATION, SYNTHETIC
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
from app.services import montecarlo
from app.services.montecarlo import (
    BootstrapRequest,
    PriceRequest,
    RunRequest,
    SimulationShown,
    SyntheticRequest,
)
from app.services.requests import Queued
from app.worker import Worker

router = APIRouter(prefix="/montecarlo", tags=["quant"])
MAKES_ONE = [DEMO_AND_OWNER, CREATES_JOB]
REFUSED = errors(
    *(NOT_FOUND, INSUFFICIENT_DATA, LIMIT_EXCEEDED, VALIDATION, RATE_LIMITED, QUEUE_FULL)
)
ABOUT_A_RUN = {**REFUSED, **errors(CONFLICT)}


def _started(request: Request, answer: Envelope[Queued]) -> Envelope[Queued]:
    worker: Worker = request.app.state.worker
    worker.wake()
    return answer


@router.post("/bootstrap", status_code=202, dependencies=MAKES_ONE, responses=ABOUT_A_RUN)
def run_bootstrap(
    body: BootstrapRequest,
    _: Annotated[NoQuery, Query()],
    request: Request,
    data: Data,
    changes: Changes,
) -> Envelope[Queued]:
    """How much the Sharpe ratio, the CAGR and the drawdown of a run depend on its days."""
    return _started(request, montecarlo.submit_of_run(data, changes, BOOTSTRAP, body))


@router.post("/permutation", status_code=202, dependencies=MAKES_ONE, responses=ABOUT_A_RUN)
def run_permutation(
    body: RunRequest,
    _: Annotated[NoQuery, Query()],
    request: Request,
    data: Data,
    changes: Changes,
) -> Envelope[Queued]:
    """Is the timing better than chance, after choosing among all configs of the family?"""
    return _started(request, montecarlo.submit_of_run(data, changes, PERMUTATION, body))


@router.post("/cost_stress", status_code=202, dependencies=MAKES_ONE, responses=ABOUT_A_RUN)
def run_cost_stress(
    body: RunRequest,
    _: Annotated[NoQuery, Query()],
    request: Request,
    data: Data,
    changes: Changes,
) -> Envelope[Queued]:
    """What is left with 0.5 to 3 times the costs, and up to two days too late."""
    return _started(request, montecarlo.submit_of_run(data, changes, COST_STRESS, body))


@router.post("/synthetic", status_code=202, dependencies=MAKES_ONE, responses=ABOUT_A_RUN)
def run_synthetic(
    body: SyntheticRequest,
    _: Annotated[NoQuery, Query()],
    request: Request,
    data: Data,
    changes: Changes,
) -> Envelope[Queued]:
    """How often does the audit pass on markets where timing cannot make money?"""
    return _started(request, montecarlo.submit_of_run(data, changes, SYNTHETIC, body))


@router.post(
    "/price",
    status_code=202,
    dependencies=MAKES_ONE,
    responses={**REFUSED, **errors(LIMIT_EXCEEDED, RF_REQUIRED, INSUFFICIENT_DATA, VALIDATION)},
)
def run_price(
    body: PriceRequest,
    _: Annotated[NoQuery, Query()],
    request: Request,
    data: Data,
    changes: Changes,
    now: Now,
) -> Envelope[Queued]:
    """Possible prices under stated assumptions. It is not a forecast."""
    return _started(request, montecarlo.submit_price(data, changes, body, now))


@router.get("/{simulation_id}", dependencies=[DEMO_AND_OWNER], responses=errors(NOT_FOUND))
def get_simulation(
    simulation_id: UUID, _: Annotated[NoQuery, Query()], data: Data
) -> Envelope[SimulationShown]:
    """A finished one of any kind, by the `resource_id` of its job. Until then it is not found."""
    return montecarlo.show(data, simulation_id)

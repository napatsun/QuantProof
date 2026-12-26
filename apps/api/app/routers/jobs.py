from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Query, Request

from app.auth.access import DEMO_AND_OWNER, WRITES, Changes, Data
from app.errors import CONFLICT, NOT_FOUND
from app.schemas import Envelope, NoQuery, errors
from app.services import jobs
from app.services.jobs import JobStatus
from app.worker import Worker

router = APIRouter(prefix="/jobs", tags=["quant"])


@router.get("/{job_id}", dependencies=[DEMO_AND_OWNER], responses=errors(NOT_FOUND))
def get_job(job_id: UUID, _: Annotated[NoQuery, Query()], data: Data) -> Envelope[JobStatus]:
    """Only a job of the caller. The one of somebody else is not found."""
    return jobs.show(data, job_id)


@router.delete(
    "/{job_id}", dependencies=[DEMO_AND_OWNER, WRITES], responses=errors(NOT_FOUND, CONFLICT)
)
def cancel_job(
    job_id: UUID, _: Annotated[NoQuery, Query()], request: Request, data: Data, changes: Changes
) -> Envelope[JobStatus]:
    """End a job that waits or runs. Nothing of it is kept, and it counts no trial."""
    answer = jobs.cancel(data, changes, job_id)
    worker: Worker = request.app.state.worker
    worker.cancel(job_id)
    return answer

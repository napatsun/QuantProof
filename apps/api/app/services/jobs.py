"""One job of the caller, and how to end it (spec 05, section 3)."""

from datetime import datetime
from typing import Literal
from uuid import UUID

from pydantic import Field

from app.db import research
from app.db.jobs import SENSITIVITY, WALK_FORWARD, Writer
from app.db.read import Reader
from app.errors import CONFLICT, NOT_FOUND, ApiError
from app.schemas import Envelope, Model, WarningItem
from app.services.answers import meta


class JobStatus(Model):
    id: UUID
    kind: str
    status: Literal["queued", "running", "succeeded", "failed", "interrupted", "cancelled"]
    progress: float = Field(description="From 0 to 1")
    resource_id: UUID | None = Field(
        description="For /backtests/{id} or /audits/{id}. After a walk-forward or a sensitivity: "
        "the run, for /backtests/{id}/walk-forward or /sensitivity. After a Monte Carlo: for "
        "/montecarlo/{id}. Only after `succeeded`"
    )
    error_code: str | None = Field(description="Only after `failed`")
    created_at: datetime
    finished_at: datetime | None
    expires_at: datetime | None


def show(reader: Reader, job_id: UUID) -> Envelope[JobStatus]:
    row = research.job(reader, job_id)
    if row is None:
        raise ApiError(NOT_FOUND)
    request = row.pop("request")
    warnings = [WarningItem(**one) for one in request.get("warnings", [])]
    sources = row.pop("sources")
    result = request["run_id"] if row["kind"] in (WALK_FORWARD, SENSITIVITY) else row["id"]
    data = JobStatus(**row, resource_id=result if row["status"] == "succeeded" else None)
    return Envelope(data=data, meta=meta(reader.is_demo, sources, warnings=warnings))


def cancel(reader: Reader, writer: Writer, job_id: UUID) -> Envelope[JobStatus]:
    ended = writer.cancel(job_id)  # before the reader looks: it sees the state of its first query
    answer = show(reader, job_id)
    if not ended:
        raise ApiError(CONFLICT, {"status": answer.data.status})
    return answer

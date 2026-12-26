from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Query

from app.auth.access import DEMO_AND_OWNER, Data
from app.errors import NOT_FOUND
from app.schemas import Envelope, NoQuery, errors
from app.services import audits
from app.services.audits import AuditDetail, AuditList, AuditsQuery

router = APIRouter(prefix="/audits", tags=["quant"])


@router.get("", dependencies=[DEMO_AND_OWNER], responses=errors(NOT_FOUND))
def get_audits(query: Annotated[AuditsQuery, Query()], data: Data) -> Envelope[AuditList]:
    """The audits of one run, newest first."""
    return audits.list_audits(data, query)


@router.get("/{audit_id}", dependencies=[DEMO_AND_OWNER], responses=errors(NOT_FOUND))
def get_audit(audit_id: UUID, _: Annotated[NoQuery, Query()], data: Data) -> Envelope[AuditDetail]:
    """The report as it was made. `meta.warnings` says what has changed since then."""
    return audits.show_audit(data, audit_id)

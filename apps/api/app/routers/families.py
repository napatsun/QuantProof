from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Query

from app.auth.access import (
    DEMO_AND_OWNER,
    OWNER_ONLY,
    WRITES,
    Changes,
    Data,
    OwnerChanges,
)
from app.errors import NOT_FOUND
from app.schemas import Envelope, NoQuery, errors
from app.services import families
from app.services.families import ExternalTrials, FamilyItem, FamilyList, NewFamily
from app.services.paging import PageQuery

router = APIRouter(prefix="/families", tags=["quant"])


@router.get("", dependencies=[DEMO_AND_OWNER])
def get_families(query: Annotated[PageQuery, Query()], data: Data) -> Envelope[FamilyList]:
    """Newest first, without the hidden ones. Empty for a visitor without a session."""
    return families.list_families(data, query)


@router.post("", status_code=201, dependencies=[DEMO_AND_OWNER, WRITES])
def create_family(
    body: NewFamily, _: Annotated[NoQuery, Query()], data: Data, changes: Changes
) -> Envelope[FamilyItem]:
    """A hypothesis, written down before anything is run for it."""
    return families.create(data, changes, body)


@router.put(
    "/{family_id}/external-trials",
    dependencies=[DEMO_AND_OWNER, WRITES],
    responses=errors(NOT_FOUND),
)
def set_external_trials(
    family_id: UUID,
    body: ExternalTrials,
    _: Annotated[NoQuery, Query()],
    data: Data,
    changes: Changes,
) -> Envelope[FamilyItem]:
    """The new total of configs that were tried elsewhere. It never goes down."""
    return families.set_external_trials(data, changes, family_id, body.external_trials)


@router.post("/{family_id}/hide", dependencies=[OWNER_ONLY], responses=errors(NOT_FOUND))
def hide_family(
    family_id: UUID, _: Annotated[NoQuery, Query()], data: Data, changes: OwnerChanges
) -> Envelope[FamilyItem]:
    """Out of the list. Its trials are never deleted, and it can still be read by its id."""
    return families.hide(data, changes, family_id)

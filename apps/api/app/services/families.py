"""Families: one hypothesis and everything that was tried for it (spec 05, section 4.2)."""

from datetime import datetime
from typing import Annotated
from uuid import UUID

from pydantic import AfterValidator, Field, StringConstraints
from pydantic_core import PydanticCustomError

from app.db import research
from app.db.jobs import BelowCurrentError, NoFamilyError, OwnerWriter, Writer
from app.db.read import Reader
from app.db.research import Count
from app.errors import NOT_FOUND, ApiError, invalid
from app.schemas import Envelope, Model
from app.services.answers import meta
from app.services.paging import PageQuery, split

MAX_EXTERNAL = 1_000_000


def _can_be_stored(value: str) -> str:
    """Postgres has no zero character, and half of a surrogate pair is not a character."""
    if "\0" in value or any("\ud800" <= letter <= "\udfff" for letter in value):
        raise PydanticCustomError("character_not_allowed", "a character cannot be stored")
    return value


Name = Annotated[
    str,
    StringConstraints(strip_whitespace=True, min_length=1, max_length=100),
    AfterValidator(_can_be_stored),
]
Hypothesis = Annotated[
    str,
    StringConstraints(strip_whitespace=True, min_length=1, max_length=1000),
    AfterValidator(_can_be_stored),
]


class NewFamily(Model):
    name: Name
    hypothesis: Hypothesis
    external_trials: int = Field(
        0, ge=0, le=MAX_EXTERNAL, strict=True, description="Configs that were tried elsewhere"
    )


class ExternalTrials(Model):
    external_trials: int = Field(
        ge=0,
        le=MAX_EXTERNAL,
        strict=True,
        description="The new total. It can be the same or more, never less",
    )


class FamilyItem(Model):
    id: UUID
    name: str
    hypothesis: str
    external_trials: int
    n_trials: int = Field(description="N: different configs plus `external_trials`")
    n_runs: int
    is_hidden: bool
    created_at: datetime
    expires_at: datetime | None = Field(description="Only in the demo: 24 hours after the start")


class FamilyList(Model):
    items: list[FamilyItem]
    next_cursor: str | None


def _item(family: research.Family, count: Count) -> FamilyItem:
    return FamilyItem(
        id=family.id,
        name=family.name,
        hypothesis=family.hypothesis,
        external_trials=family.external_trials,
        n_trials=count.trials,
        n_runs=count.runs,
        is_hidden=family.is_hidden,
        created_at=family.created_at,
        expires_at=family.expires_at,
    )


def list_families(reader: Reader, page: PageQuery) -> Envelope[FamilyList]:
    found = research.families(reader, page.limit + 1, page.before)
    shown, cursor = split(found, page.limit)
    counts = research.counts(reader, shown)
    items = [_item(family, counts[family.id]) for family in shown]
    return Envelope(data=FamilyList(items=items, next_cursor=cursor), meta=meta(reader.is_demo))


def find(reader: Reader, family_id: UUID) -> research.Family:
    family = research.family(reader, family_id)
    if family is None:  # the same answer for one of somebody else
        raise ApiError(NOT_FOUND)
    return family


def _show(reader: Reader, family_id: UUID) -> Envelope[FamilyItem]:
    family = find(reader, family_id)
    count = research.counts(reader, [family])[family_id]
    return Envelope(data=_item(family, count), meta=meta(reader.is_demo))


# The reader sees the state of its first query, so each of these writes before it reads.


def create(reader: Reader, writer: Writer, new: NewFamily) -> Envelope[FamilyItem]:
    family_id = writer.create_family(new.name, new.hypothesis, new.external_trials)
    return _show(reader, family_id)


def set_external_trials(
    reader: Reader, writer: Writer, family_id: UUID, total: int
) -> Envelope[FamilyItem]:
    try:
        writer.set_external_trials(family_id, total)
    except NoFamilyError:
        raise ApiError(NOT_FOUND) from None
    except BelowCurrentError:
        raise invalid(("body.external_trials", "below_current")) from None
    return _show(reader, family_id)


def hide(reader: Reader, writer: OwnerWriter, family_id: UUID) -> Envelope[FamilyItem]:
    try:
        writer.hide(family_id)
    except NoFamilyError:
        raise ApiError(NOT_FOUND) from None
    return _show(reader, family_id)

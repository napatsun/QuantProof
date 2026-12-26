"""Pages of a list, newest first (spec 05, section 2)."""

import base64
import json
from collections.abc import Sequence
from datetime import datetime
from typing import Protocol
from uuid import UUID

from pydantic import Field

from app.db.research import Page
from app.errors import invalid
from app.schemas import Model


class PageQuery(Model):
    limit: int = Field(100, ge=1, le=1000)
    cursor: str | None = Field(
        None, max_length=200, description="`next_cursor` of the page before this one"
    )

    @property
    def before(self) -> Page | None:
        if self.cursor is None:
            return None
        try:
            at, last = json.loads(base64.urlsafe_b64decode(self.cursor.encode()))
            found = datetime.fromisoformat(at), UUID(last)
            if found[0].tzinfo is None:
                raise ValueError("no time zone")
            return found
        except ValueError, TypeError, AttributeError:
            raise invalid(("query.cursor", "not_a_cursor")) from None


class Item(Protocol):
    @property
    def id(self) -> UUID: ...
    @property
    def created_at(self) -> datetime: ...


def split[T: Item](found: Sequence[T], limit: int) -> tuple[Sequence[T], str | None]:
    """`found` has one more than `limit` if there is a next page. Also returns its cursor."""
    if len(found) <= limit:
        return found, None
    last = found[limit - 1]
    content = json.dumps([last.created_at.isoformat(), str(last.id)])
    return found[:limit], base64.urlsafe_b64encode(content.encode()).decode()

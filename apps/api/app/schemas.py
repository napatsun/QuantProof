"""The form of every answer (spec 05, section 2)."""

from datetime import date
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from app.errors import STATUS

Freshness = Literal["live", "delayed", "eod", "estimated", "simulated", "stale"]


class Model(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class NoQuery(Model):
    """For a route without parameters: anything that is sent is an error."""


class NoBody(Model):
    """For a POST without fields: anything that is sent is an error."""


class WarningItem(Model):
    code: str
    args: dict[str, Any] = {}


class Note(BaseModel):
    """About one value: why it is empty, or what to know about it. Can have more details."""

    model_config = ConfigDict(extra="allow", allow_inf_nan=False)

    empty: str | None = None
    warnings: list[WarningItem] = []


Notes = dict[str, Note]


class Meta(Model):
    sources: list[str] = Field(description="Every source of the data, with the codes of spec 03")
    as_of: date | None = Field(description="The day of the prices, not of the request")
    freshness: Freshness | None = Field(description="None: the answer has no market data")
    is_demo: bool
    warnings: list[WarningItem] = Field(description="About the whole answer")


class Envelope[T](Model):
    data: T
    meta: Meta


class ErrorBody(Model):
    code: str
    message_key: str
    details: dict[str, Any]
    request_id: str


class ErrorAnswer(Model):
    error: ErrorBody


def errors(*codes: str) -> dict[int | str, dict[str, Any]]:
    """For `responses` of a route."""
    named: dict[int | str, list[str]] = {}
    for code in codes:
        named.setdefault(STATUS[code], []).append(code)
    return {
        status: {"model": ErrorAnswer, "description": " or ".join(found)}
        for status, found in named.items()
    }

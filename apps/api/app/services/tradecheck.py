"""Trade Check (spec 05, section 4.4; 07, section 10): an answer at once, and nothing is kept.

The file is only in memory. No error repeats anything that was sent: not a value, not the name of
the file, and not the name of a column in it.
"""

import json
from collections.abc import AsyncGenerator, Mapping
from typing import Any, Final, Literal, Self

from pydantic import Field, TypeAdapter, ValidationError, field_validator, model_validator
from pydantic_core import PydanticCustomError
from quanttouchstone.tradecheck import CsvInvalid, Problem, TradeCheck, check_equity, check_trades
from quanttouchstone.tradecheck.check import MAX_EXTRA_COST
from quanttouchstone.tradecheck.reader import (
    EQUITY_COLUMNS,
    MAX_BYTES,
    OPTIONAL,
    TRADE_COLUMNS,
)
from starlette.datastructures import Headers, UploadFile
from starlette.formparsers import MultiPartException, MultiPartParser

from app.errors import CSV_INVALID, FILE_TOO_LARGE, ApiError, invalid
from app.schemas import Envelope, Model
from app.services.answers import meta
from app.services.requests import MAX_SEED

FILE = "file"
MAX_FIELD_BYTES = 4_096
MAX_BODY = MAX_BYTES + 65_536
"""With the other fields and the lines between the parts."""
MAX_PROBLEMS = 100
COLUMNS = {"trades": TRADE_COLUMNS, "equity": EQUITY_COLUMNS}


class CheckRequest(Model):
    """Every field but the file. They come as text."""

    format: Literal["trades", "equity"]
    columns: dict[str, str] = Field({}, description="The standard name and the name in the file")
    initial_capital: float | None = Field(None, gt=0, description="Needed for trades, only there")
    n_tried: int = Field(ge=1, le=MAX_SEED, description="Strategies or accounts, with this one")
    extra_cost_bps: float | None = Field(
        None, ge=0, le=MAX_EXTRA_COST, description="For each side, only for trades. Default 0"
    )
    drawdown_level: float = Field(-0.20, ge=-0.95, le=-0.01)
    seed: int = Field(42, ge=0, le=MAX_SEED)

    @field_validator("columns", mode="before")
    @classmethod
    def from_json(cls, sent: Any) -> Any:
        try:
            return json.loads(sent) if isinstance(sent, str) else sent
        except ValueError, RecursionError:
            raise PydanticCustomError("json_invalid", "columns is not JSON") from None

    @model_validator(mode="after")
    def fits_the_format(self) -> Self:
        if self.format == "trades" and self.initial_capital is None:
            raise PydanticCustomError("initial_capital_missing", "trades need initial_capital")
        if self.format == "equity" and (self.initial_capital, self.extra_cost_bps) != (None, None):
            raise PydanticCustomError(
                "only_for_trades", "initial_capital and extra_cost_bps are only for trades"
            )
        names = COLUMNS[self.format]
        if not set(self.columns) <= set(names):
            raise PydanticCustomError("unknown_column", "columns has a name that is not standard")
        in_file = [
            self.columns.get(name, name).strip()
            for name in names
            if name != OPTIONAL or name in self.columns
        ]
        if len(set(in_file)) != len(in_file):
            raise PydanticCustomError("same_column_twice", "two names have the same column")
        return self


FORM: Final[dict[str, Any]] = {
    **CheckRequest.model_json_schema(),
    "title": "TradeCheckForm",
}
FORM["properties"] = {
    FILE: {"type": "string", "format": "binary", "description": "CSV in UTF-8, up to 2 MB"},
    **FORM["properties"],
    "columns": {"type": "string", "description": "JSON: the standard name and the one in the file"},
}
FORM["required"] = [FILE, *FORM["required"]]


SHOWN = TypeAdapter(TradeCheck)


class InMemory(MultiPartParser):
    """The usual parser writes a file of more than 1 MB to the disk."""

    spool_max_size = MAX_BODY + 1


async def read_form(headers: Headers, stream: AsyncGenerator[bytes]) -> tuple[bytes, CheckRequest]:
    """Stops at the limit, also if the size was not said before, or was not true."""
    if not headers.get("content-type", "").lower().startswith("multipart/form-data"):
        raise invalid(("body", "multipart_required"))
    if (said := headers.get("content-length", "")).isdecimal() and int(said) > MAX_BODY:
        raise _too_large()

    async def limited() -> AsyncGenerator[bytes]:
        size = 0
        async for chunk in stream:
            size += len(chunk)
            if size > MAX_BODY:
                raise _too_large()
            yield chunk

    parser = InMemory(
        headers,
        limited(),
        max_files=1,
        max_fields=len(CheckRequest.model_fields),
        max_part_size=MAX_FIELD_BYTES,
    )
    try:
        form = await parser.parse()
    except MultiPartException:
        raise invalid(("body", "multipart_invalid")) from None
    try:
        items = form.multi_items()
        names = [name for name, _ in items]
        if len(set(names)) != len(names):
            raise invalid(("body", "field_repeated"))
        sent = dict(items)
        file = sent.pop(FILE, None)
        if not isinstance(file, UploadFile):
            raise invalid((f"body.{FILE}", "missing" if file is None else "not_a_file"))
        data = await file.read()
    finally:
        await form.close()
    if len(data) > MAX_BYTES:
        raise _too_large()
    return data, _checked(sent)


def _checked(sent: Mapping[str, Any]) -> CheckRequest:
    try:
        return CheckRequest.model_validate(sent)
    except ValidationError as error:
        problems = error.errors(include_url=False, include_context=False, include_input=False)
    known = CheckRequest.model_fields
    # Only the first part of a place: the next one is a name that was sent.
    fields: dict[tuple[str, str], None] = {}
    for one in problems:
        name = one["loc"][0] if one["loc"] else None
        fields["body" if name not in known else f"body.{name}", one["type"]] = None
    raise invalid(*fields)


def _too_large() -> ApiError:
    return ApiError(FILE_TOO_LARGE, {"max_bytes": MAX_BYTES})


def check(data: bytes, asked: CheckRequest, *, is_demo: bool) -> Envelope[TradeCheck]:
    problems: tuple[Problem, ...]
    try:
        found = _check(data, asked).as_dict()
    except CsvInvalid as error:
        problems = error.problems
    else:
        return Envelope(data=SHOWN.validate_python(found), meta=meta(is_demo))
    shown = [
        {"code": one.code, "row": one.row, "column": one.column} for one in problems[:MAX_PROBLEMS]
    ]
    raise ApiError(CSV_INVALID, {"problems": shown, "count": len(problems)})


def _check(data: bytes, asked: CheckRequest) -> TradeCheck:
    if asked.format == "equity":
        return check_equity(
            data,
            n_tried=asked.n_tried,
            columns=asked.columns,
            drawdown_level=asked.drawdown_level,
            seed=asked.seed,
        )
    return check_trades(
        data,
        initial_capital=asked.initial_capital or 0,  # the form has checked it
        n_tried=asked.n_tried,
        columns=asked.columns,
        extra_cost_bps=asked.extra_cost_bps or 0,
        drawdown_level=asked.drawdown_level,
        seed=asked.seed,
    )

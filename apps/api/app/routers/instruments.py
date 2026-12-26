from datetime import date
from typing import Annotated, Self

from fastapi import APIRouter, Path, Query
from pydantic import Field, model_validator
from pydantic_core import PydanticCustomError

from app.auth.access import DEMO_AND_OWNER, Data, Now
from app.db.indicators import SERIES
from app.errors import NOT_FOUND
from app.schemas import Envelope, Model, NoQuery, errors
from app.services import instruments
from app.services.instruments import Instrument, Prices, SearchResult

router = APIRouter(prefix="/instruments", tags=["instruments"])

InstrumentId = Annotated[int, Path(ge=1, le=2**31 - 1)]
CHOICE = "|".join(SERIES)


class SearchQuery(Model):
    # Without control characters: Postgres refuses the first of them.
    q: str = Field(
        min_length=1,
        max_length=50,
        pattern=r"^[^\x00-\x1f\x7f]*[^\x00-\x20\x7f][^\x00-\x1f\x7f]*$",
        description="The start of a symbol, or a part of a name",
    )
    limit: int = Field(20, ge=1, le=50)


class PricesQuery(Model):
    first: date | None = Field(None, alias="from")
    last: date | None = Field(None, alias="to", description="This day is included")
    indicators: str | None = Field(
        None,
        pattern=rf"^({CHOICE})(,({CHOICE}))*$",
        description=f"One or more of {', '.join(SERIES)}, with a comma between them",
        examples=["ema50,rsi14"],
    )

    @model_validator(mode="after")
    def in_order(self) -> Self:
        if self.first and self.last and self.first > self.last:
            raise PydanticCustomError("from_after_to", "from is after to")
        return self


@router.get("/search", dependencies=[DEMO_AND_OWNER])
def search(query: Annotated[SearchQuery, Query()], data: Data) -> Envelope[SearchResult]:
    """Instruments that are in use, the best match first."""
    return instruments.search(data, query.q.strip(), query.limit)


@router.get("/{instrument_id}", dependencies=[DEMO_AND_OWNER], responses=errors(NOT_FOUND))
def get_instrument(
    instrument_id: InstrumentId, _: Annotated[NoQuery, Query()], data: Data, now: Now
) -> Envelope[Instrument]:
    """Names, last close, reports, ratios and the times where a dividend may be missing."""
    return instruments.instrument(data, instrument_id, now)


@router.get("/{instrument_id}/prices", dependencies=[DEMO_AND_OWNER], responses=errors(NOT_FOUND))
def get_prices(
    instrument_id: InstrumentId, query: Annotated[PricesQuery, Query()], data: Data, now: Now
) -> Envelope[Prices]:
    """Daily bars, adjusted for splits and not for dividends. All days without `from` and `to`."""
    names = dict.fromkeys(query.indicators.split(",")) if query.indicators else {}
    return instruments.prices(data, instrument_id, query.first, query.last, list(names), now)

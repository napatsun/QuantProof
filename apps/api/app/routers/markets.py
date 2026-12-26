from typing import Annotated

from fastapi import APIRouter, Query
from pydantic import Field

from app.auth.access import DEMO_AND_OWNER, Data, Now
from app.errors import NOT_FOUND
from app.schemas import Envelope, Model, errors
from app.services.heatmap import Heatmap, Period, heatmap

router = APIRouter(prefix="/markets", tags=["markets"])


class HeatmapQuery(Model):
    universe: str | None = Field(
        None, pattern=r"^[A-Z0-9]{1,20}$", description="The default is SP500, or DEMO in the demo"
    )
    period: Period = "1d"


@router.get("/heatmap", dependencies=[DEMO_AND_OWNER], responses=errors(NOT_FOUND))
def get_heatmap(query: Annotated[HeatmapQuery, Query()], data: Data, now: Now) -> Envelope[Heatmap]:
    """Every member of the index with its change and market cap. Closing prices only."""
    return heatmap(data, query.universe, query.period, now)

from typing import Annotated, Literal

from fastapi import APIRouter, Query
from quanttouchstone.backtest.strategies import STRATEGIES

from app.auth.access import DEMO_AND_OWNER, CurrentCaller
from app.schemas import Envelope, Model, NoQuery
from app.services.answers import meta

router = APIRouter(tags=["quant"])


class ParameterInfo(Model):
    name: str
    kind: Literal["integer", "decimal"]
    minimum: int
    maximum: int


class LessThan(Model):
    smaller: str
    larger: str


class StrategyInfo(Model):
    code: str
    parameters: list[ParameterInfo]
    less_than: list[LessThan]
    """Pairs of parameters where one must be below the other."""
    needs_seed: bool


class StrategyList(Model):
    items: list[StrategyInfo]


@router.get("/strategies", dependencies=[DEMO_AND_OWNER])
def get_strategies(_: Annotated[NoQuery, Query()], caller: CurrentCaller) -> Envelope[StrategyList]:
    """The strategies with their parameters and limits. No market data."""
    items = [
        StrategyInfo(
            code=one.code,
            parameters=[
                ParameterInfo(name=p.name, kind=p.kind, minimum=p.minimum, maximum=p.maximum)
                for p in one.parameters
            ],
            less_than=[LessThan(smaller=small, larger=large) for small, large in one.less_than],
            needs_seed=one.needs_seed,
        )
        for one in STRATEGIES.values()
    ]
    return Envelope(data=StrategyList(items=items), meta=meta(caller.is_demo))

from typing import Annotated

from fastapi import APIRouter, Query, Request
from quanttouchstone.tradecheck import TradeCheck
from starlette.concurrency import run_in_threadpool

from app.auth.access import CHECKS_TRADES, DEMO_AND_OWNER, CurrentCaller
from app.errors import CSV_INVALID, FILE_TOO_LARGE, RATE_LIMITED, VALIDATION
from app.schemas import Envelope, NoQuery, errors
from app.services import tradecheck

router = APIRouter(tags=["quant"])


@router.post(
    "/tradecheck",
    dependencies=[DEMO_AND_OWNER, CHECKS_TRADES],
    responses=errors(CSV_INVALID, FILE_TOO_LARGE, VALIDATION, RATE_LIMITED),
    openapi_extra={
        "requestBody": {
            "required": True,
            "content": {"multipart/form-data": {"schema": tradecheck.FORM}},
        }
    },
)
async def check_history(
    request: Request, _: Annotated[NoQuery, Query()], caller: CurrentCaller
) -> Envelope[TradeCheck]:
    """Is a trading history better than luck? Nothing of the file is stored or logged."""
    data, asked = await tradecheck.read_form(request.headers, request.stream())
    return await run_in_threadpool(tradecheck.check, data, asked, is_demo=caller.is_demo)

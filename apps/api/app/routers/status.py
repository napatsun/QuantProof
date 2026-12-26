from typing import Annotated

from fastapi import APIRouter, Query

from app.auth.access import DEMO_AND_OWNER, Data, Now
from app.schemas import Envelope, NoQuery
from app.services.status import DataStatus, data_status

router = APIRouter(prefix="/status", tags=["system"])


@router.get("/data", dependencies=[DEMO_AND_OWNER])
def get_data_status(_: Annotated[NoQuery, Query()], data: Data, now: Now) -> Envelope[DataStatus]:
    """When each source was last complete. The demo only shows how the demo was built."""
    return data_status(data, now)

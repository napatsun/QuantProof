"""Run with: uvicorn app.main:create_app --factory"""

import os

from fastapi import APIRouter, FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware

from app.errors import (
    BAD_REQUEST,
    DATABASE_UNAVAILABLE,
    INTERNAL,
    RATE_LIMITED,
    UNAUTHENTICATED,
    VALIDATION,
    add_handlers,
)
from app.limits import Limiter
from app.logs import PREFIX, REQUEST_ID, RequestLog, Unexpected, configure_logging
from app.routers import health, instruments, markets, quant, status
from app.schemas import errors
from app.startup import check_environment

EVERYWHERE = errors(
    *(BAD_REQUEST, UNAUTHENTICATED, VALIDATION, RATE_LIMITED, INTERNAL, DATABASE_UNAVAILABLE)
)


def create_app() -> FastAPI:
    check_environment(os.environ)
    configure_logging()
    app = FastAPI(title="QuantTouchstone API", version="0.1.0")
    app.state.limiter = Limiter()
    add_handlers(app)

    # The last one added is the outermost.
    app.add_middleware(Unexpected)
    app.add_middleware(GZipMiddleware, minimum_size=1000)
    if origin := os.environ.get("WEB_ORIGIN", "").strip():
        app.add_middleware(
            CORSMiddleware,
            allow_origins=[origin],
            allow_methods=["GET"],
            allow_headers=["Authorization", "X-Demo-Session"],
            expose_headers=[REQUEST_ID, "Retry-After"],
        )
    app.add_middleware(RequestLog)

    app.include_router(health.router)
    v1 = APIRouter(prefix=PREFIX, responses=EVERYWHERE)
    for part in (markets, instruments, quant, status):
        v1.include_router(part.router)
    app.include_router(v1)
    return app

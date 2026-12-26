"""Run with: uvicorn app.main:create_app --factory"""

import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from anyio.to_thread import run_sync
from fastapi import APIRouter, FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware

from app.db.jobs import AUDIT, BACKTEST, SENSITIVITY, WALK_FORWARD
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
from app.routers import (
    audits,
    backtests,
    families,
    health,
    instruments,
    jobs,
    markets,
    montecarlo,
    quant,
    status,
    tradecheck,
)
from app.schemas import errors
from app.services.audits import load_audit
from app.services.calculate import load_backtest
from app.services.checks import load_sensitivity, load_walk_forward
from app.services.montecarlo import KINDS
from app.services.montecarlo import load as load_simulation
from app.startup import check_environment
from app.worker import Worker, task

EVERYWHERE = errors(
    *(BAD_REQUEST, UNAUTHENTICATED, VALIDATION, RATE_LIMITED, INTERNAL, DATABASE_UNAVAILABLE)
)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    worker: Worker = app.state.worker
    worker.start()
    try:
        yield
    finally:
        await run_sync(worker.stop)


def create_app() -> FastAPI:
    check_environment(os.environ)
    configure_logging()
    app = FastAPI(title="QuantTouchstone API", version="0.1.0", lifespan=lifespan)
    app.state.limiter = Limiter()
    app.state.worker = Worker(
        {
            BACKTEST: task(load_backtest),
            WALK_FORWARD: task(load_walk_forward),
            SENSITIVITY: task(load_sensitivity),
            AUDIT: task(load_audit),
            **{kind: task(load_simulation(kind)) for kind in KINDS},
        }
    )
    add_handlers(app)

    # The last one added is the outermost.
    app.add_middleware(Unexpected)
    app.add_middleware(GZipMiddleware, minimum_size=1000)
    if origin := os.environ.get("WEB_ORIGIN", "").strip():
        app.add_middleware(
            CORSMiddleware,
            allow_origins=[origin],
            allow_methods=["GET", "POST", "PUT", "DELETE"],
            allow_headers=["Authorization", "Content-Type", "X-Demo-Session"],
            expose_headers=[REQUEST_ID, "Retry-After"],
        )
    app.add_middleware(RequestLog)

    app.include_router(health.router)
    v1 = APIRouter(prefix=PREFIX, responses=EVERYWHERE)
    for part in (
        *(markets, instruments, quant, families, backtests, audits, montecarlo, tradecheck),
        *(jobs, status),
    ):
        v1.include_router(part.router)
    app.include_router(v1)
    return app

"""Run with: uvicorn app.main:create_app --factory"""

import os

from fastapi import FastAPI

from app.routers import health
from app.startup import check_environment


def create_app() -> FastAPI:
    check_environment(os.environ)
    app = FastAPI(title="QuantTouchstone API")
    app.include_router(health.router)
    return app

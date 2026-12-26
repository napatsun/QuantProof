"""Errors in the form of spec 05, section 2. No answer has a stored value or an address in it."""

from collections.abc import Mapping
from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from sqlalchemy.exc import ArgumentError, InterfaceError, OperationalError
from starlette.exceptions import HTTPException

BAD_REQUEST = "BAD_REQUEST"
UNAUTHENTICATED = "UNAUTHENTICATED"
NOT_FOUND = "NOT_FOUND"
METHOD_NOT_ALLOWED = "METHOD_NOT_ALLOWED"
VALIDATION = "VALIDATION"
RATE_LIMITED = "RATE_LIMITED"
INTERNAL = "INTERNAL"
DATABASE_UNAVAILABLE = "DATABASE_UNAVAILABLE"

STATUS = {
    BAD_REQUEST: 400,
    UNAUTHENTICATED: 401,
    NOT_FOUND: 404,
    METHOD_NOT_ALLOWED: 405,
    VALIDATION: 422,
    RATE_LIMITED: 429,
    INTERNAL: 500,
    DATABASE_UNAVAILABLE: 503,
}


class ApiError(Exception):
    """An answer that is not a success. `details` must be safe to show."""

    def __init__(
        self,
        code: str,
        details: Mapping[str, Any] | None = None,
        headers: Mapping[str, str] | None = None,
    ) -> None:
        super().__init__(code)
        self.code = code
        self.details = dict(details or {})
        self.headers = dict(headers or {})


def answer(request: Request, error: ApiError) -> JSONResponse:
    body = {
        "code": error.code,
        "message_key": f"errors.{error.code.lower()}",
        "details": error.details,
        "request_id": request.state.request_id,
    }
    return JSONResponse({"error": body}, STATUS[error.code], error.headers)


def add_handlers(app: FastAPI) -> None:
    @app.exception_handler(ApiError)
    def ours(request: Request, error: ApiError) -> JSONResponse:
        return answer(request, error)

    @app.exception_handler(RequestValidationError)
    def wrong_input(request: Request, error: RequestValidationError) -> JSONResponse:
        # Where and what kind, without the value that was sent.
        fields = [
            {"field": ".".join(map(str, one["loc"])), "problem": one["type"]}
            for one in error.errors()
        ]
        return answer(request, ApiError(VALIDATION, {"fields": fields}))

    @app.exception_handler(HTTPException)
    def of_the_framework(request: Request, error: HTTPException) -> JSONResponse:
        codes = {404: NOT_FOUND, 405: METHOD_NOT_ALLOWED}
        code = codes.get(error.status_code, BAD_REQUEST if error.status_code < 500 else INTERNAL)
        return answer(request, ApiError(code, headers=error.headers))

    # ArgumentError: DATABASE_URL is empty or not an address.
    @app.exception_handler(OperationalError)
    @app.exception_handler(InterfaceError)
    @app.exception_handler(ArgumentError)
    def no_database(request: Request, error: Exception) -> JSONResponse:
        request.state.error = type(error).__name__  # the message has the address in it
        return answer(request, ApiError(DATABASE_UNAVAILABLE))

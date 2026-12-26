"""Errors in the form of spec 05, section 2. No answer has a stored value or an address in it."""

from collections.abc import Mapping
from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from psycopg import OperationalError as ConnectionLost
from sqlalchemy.exc import ArgumentError, InterfaceError, OperationalError
from starlette.exceptions import HTTPException

BAD_REQUEST = "BAD_REQUEST"
CSV_INVALID = "CSV_INVALID"
UNAUTHENTICATED = "UNAUTHENTICATED"
NOT_FOUND = "NOT_FOUND"
METHOD_NOT_ALLOWED = "METHOD_NOT_ALLOWED"
CONFLICT = "CONFLICT"
FILE_TOO_LARGE = "FILE_TOO_LARGE"
VALIDATION = "VALIDATION"
RF_REQUIRED = "RF_REQUIRED"
LIMIT_EXCEEDED = "LIMIT_EXCEEDED"
INSUFFICIENT_DATA = "INSUFFICIENT_DATA"
RATE_LIMITED = "RATE_LIMITED"
QUEUE_FULL = "QUEUE_FULL"
INTERNAL = "INTERNAL"
DATABASE_UNAVAILABLE = "DATABASE_UNAVAILABLE"

STATUS = {
    BAD_REQUEST: 400,
    CSV_INVALID: 400,
    UNAUTHENTICATED: 401,
    NOT_FOUND: 404,
    METHOD_NOT_ALLOWED: 405,
    CONFLICT: 409,
    FILE_TOO_LARGE: 413,
    VALIDATION: 422,
    RF_REQUIRED: 422,
    LIMIT_EXCEEDED: 422,
    INSUFFICIENT_DATA: 422,
    RATE_LIMITED: 429,
    QUEUE_FULL: 429,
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


def invalid(*fields: tuple[str, str]) -> ApiError:
    """Where and what kind of problem, in the same form as for a wrong type."""
    return ApiError(
        VALIDATION, {"fields": [{"field": where, "problem": what} for where, what in fields]}
    )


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
        fields = [(".".join(map(str, one["loc"])), one["type"]) for one in error.errors()]
        return answer(request, invalid(*fields))

    @app.exception_handler(HTTPException)
    def of_the_framework(request: Request, error: HTTPException) -> JSONResponse:
        codes = {404: NOT_FOUND, 405: METHOD_NOT_ALLOWED}
        code = codes.get(error.status_code, BAD_REQUEST if error.status_code < 500 else INTERNAL)
        return answer(request, ApiError(code, headers=error.headers))

    # ArgumentError: DATABASE_URL is empty or not an address.
    @app.exception_handler(OperationalError)
    @app.exception_handler(InterfaceError)
    @app.exception_handler(ArgumentError)
    @app.exception_handler(ConnectionLost)  # while rows are written, past SQLAlchemy
    def no_database(request: Request, error: Exception) -> JSONResponse:
        request.state.error = type(error).__name__  # the message has the address in it
        return answer(request, ApiError(DATABASE_UNAVAILABLE))

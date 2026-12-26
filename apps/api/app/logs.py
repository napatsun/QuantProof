"""One JSON line for each request (spec 02, section 10).

A line has the route and not the path that was sent, no query, no header and no text of an error,
because each of these can hold something that must not be stored.
"""

import json
import logging
import time
import traceback
from datetime import UTC, datetime
from uuid import uuid4

from fastapi import Request
from starlette.datastructures import MutableHeaders
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from app.errors import INTERNAL, ApiError, answer

REQUEST_ID = "X-Request-ID"
PREFIX = "/api/v1"
logger = logging.getLogger("app.request")


class JsonLines(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        line = {
            "time": datetime.fromtimestamp(record.created, UTC).isoformat(timespec="milliseconds"),
            "level": record.levelname.lower(),
            "message": record.getMessage(),
            **getattr(record, "fields", {}),
        }
        return json.dumps(line, ensure_ascii=False)


def configure_logging() -> None:
    ours = logging.getLogger("app")
    ours.setLevel(logging.INFO)
    if not any(isinstance(handler.formatter, JsonLines) for handler in ours.handlers):
        handler = logging.StreamHandler()
        handler.setFormatter(JsonLines())
        ours.addHandler(handler)
    # Its warnings have a character of what was sent, for example of a file.
    logging.getLogger("python_multipart").setLevel(logging.CRITICAL + 1)
    # It writes the whole address with the query.
    logging.getLogger("uvicorn.access").disabled = True


def kind_and_place(error: BaseException) -> str:
    """Never the text of the error, which can have data in it."""
    places = traceback.extract_tb(error.__traceback__)[-4:]
    where = " > ".join(f"{place.filename}:{place.lineno}" for place in places)
    return f"{type(error).__name__} at {where}"


class RequestLog:
    """The outermost layer: gives each request its id and writes the line."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        request_id = uuid4().hex
        state = scope.setdefault("state", {})
        state["request_id"] = request_id
        status = 500
        started = time.perf_counter()

        async def send_with_id(message: Message) -> None:
            nonlocal status
            if message["type"] == "http.response.start":
                status = message["status"]
                MutableHeaders(scope=message)[REQUEST_ID] = request_id
            await send(message)

        try:
            await self.app(scope, receive, send_with_id)
        finally:
            fields = {
                "request_id": request_id,
                "method": scope["method"],
                "route": route_path(scope),
                "status": status,
                "ms": round((time.perf_counter() - started) * 1000, 1),
            }
            if error := state.get("error"):
                fields["error"] = error
            level = logging.ERROR if status == 500 else logging.INFO
            logger.log(level, "request", extra={"fields": fields})


class Unexpected:
    """A mistake in the code becomes a 500. It is not raised again, because the server would write
    its text, and that can have data in it."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        started = False

        async def watched(message: Message) -> None:
            nonlocal started
            started = started or message["type"] == "http.response.start"
            await send(message)

        try:
            await self.app(scope, receive, watched)
        except Exception as error:
            scope["state"]["error"] = kind_and_place(error)
            if not started:
                request = Request(scope)
                await answer(request, ApiError(INTERNAL))(scope, receive, send)


def route_path(scope: Scope) -> str:
    """The template, for example /api/v1/instruments/{instrument_id}."""
    path: str | None = getattr(scope.get("route"), "path", None)
    if path is None:
        return "(no route)"
    # The route of an included router does not know the prefix.
    return (
        path if path.startswith(PREFIX) or not scope["path"].startswith(PREFIX) else PREFIX + path
    )

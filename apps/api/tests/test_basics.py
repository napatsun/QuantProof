"""Errors, the log, the limits and CORS. Most of these need no database."""

import json
import logging
import re
from collections.abc import Callable

import pytest
from app.errors import ApiError
from app.limits import Limiter
from app.logs import JsonLines
from app.startup import StartupError, check_environment
from fastapi import FastAPI
from fastapi.testclient import TestClient

STRATEGIES = "/api/v1/strategies"
HEATMAP = "/api/v1/markets/heatmap"


def lines(caplog: pytest.LogCaptureFixture) -> list[dict[str, object]]:
    """What is written, through the real format."""
    return [json.loads(JsonLines().format(record)) for record in caplog.records]


def test_a_line_for_each_request_and_nothing_secret(
    no_database: TestClient, caplog: pytest.LogCaptureFixture
) -> None:
    session = "7b1f9f0e-0000-4000-8000-00000000abcd"
    sent = {"X-Demo-Session": session, "Cookie": "secret-c", "X-Visitor-Ticket": "secret-v"}
    first = no_database.get(STRATEGIES, headers=sent)
    no_database.get(f"{STRATEGIES}?email=secret-q", headers=sent)
    no_database.get("/api/v1/secret-path")
    no_database.get(STRATEGIES, headers={"Authorization": "Bearer secret-t"})
    no_database.get("/api/v1/instruments/12", headers=sent)
    found = lines(caplog)
    assert [(one["route"], one["status"]) for one in found] == [
        (STRATEGIES, 200),
        (STRATEGIES, 422),
        ("(no route)", 404),
        (STRATEGIES, 401),
        ("/api/v1/instruments/{instrument_id}", 503),
    ]
    assert found[0]["request_id"] == first.headers["X-Request-ID"]
    assert found[0].keys() == {
        *("time", "level", "message", "request_id", "method", "route", "status", "ms"),
    }
    written = json.dumps(found)
    assert "secret" not in written and "hidden" not in written and session not in written


def test_the_server_writes_no_addresses(no_database: TestClient) -> None:
    assert logging.getLogger("uvicorn.access").disabled


def test_a_mistake_in_the_code(no_database: TestClient, caplog: pytest.LogCaptureFixture) -> None:
    app = no_database.app
    assert isinstance(app, FastAPI)

    @app.get("/broken")
    def broken() -> None:
        raise RuntimeError("secret-value")

    answer = no_database.get("/broken", headers={"Origin": "http://127.0.0.1:3000"})
    body = answer.json()["error"]
    assert (answer.status_code, body["code"], body["details"]) == (500, "INTERNAL", {})
    assert body["message_key"] == "errors.internal"
    assert body["request_id"] == answer.headers["X-Request-ID"]
    assert answer.headers["access-control-allow-origin"] == "http://127.0.0.1:3000"
    (line,) = lines(caplog)
    assert line["level"] == "error"
    assert re.match(r"RuntimeError at .*test_basics\.py:\d+$", str(line["error"]))
    assert "secret-value" not in caplog.text + answer.text


@pytest.mark.parametrize("url", [None, "", "not an address hidden", "nodriver://hidden@x/y"])
def test_the_database_is_closed(
    no_database: TestClient,
    make_app: Callable[[str], FastAPI],
    caplog: pytest.LogCaptureFixture,
    url: str | None,
) -> None:
    client = no_database if url is None else TestClient(make_app(url))
    answer = client.get(HEATMAP)
    if url == "nodriver://hidden@x/y":  # a wrong setting, which waiting does not repair either
        assert answer.status_code in (500, 503)
    else:
        assert (answer.status_code, answer.json()["error"]["code"]) == (
            503,
            "DATABASE_UNAVAILABLE",
        )
        assert answer.json()["error"]["details"] == {}
    for text in (answer.text, caplog.text, json.dumps(lines(caplog))):
        assert "hidden" not in text and "127.0.0.1" not in text and "port" not in text
    assert client.get(STRATEGIES).status_code == 200  # the rest still works


def test_what_was_sent_is_not_repeated(demo: TestClient) -> None:
    answer = demo.get(f"{HEATMAP}?period=secret-p&universe=secret-u")
    error = answer.json()["error"]
    assert (answer.status_code, error["code"]) == (422, "VALIDATION")
    assert error["details"]["fields"] == [
        {"field": "query.universe", "problem": "string_pattern_mismatch"},
        {"field": "query.period", "problem": "literal_error"},
    ]
    assert "secret" not in answer.text


def test_method_and_session(no_database: TestClient) -> None:
    answer = no_database.post(STRATEGIES)
    assert (answer.status_code, answer.json()["error"]["code"]) == (405, "METHOD_NOT_ALLOWED")
    assert "GET" in answer.headers["allow"]
    answer = no_database.get(STRATEGIES, headers={"X-Demo-Session": "no uuid"})
    assert (answer.status_code, answer.json()["error"]["code"]) == (400, "BAD_REQUEST")
    assert no_database.get(STRATEGIES).status_code == 200


# --- limits


def test_limits_of_the_demo(no_database: TestClient) -> None:
    def ask(session: str | None) -> int:
        return no_database.get(
            STRATEGIES, headers={"X-Demo-Session": session} if session else {}
        ).status_code

    no_database.app.state.limiter = Limiter(lambda: 100.0)  # type: ignore[attr-defined]
    sessions = [None, *(f"7b1f9f0e-0000-4000-8000-00000000000{n}" for n in range(1, 6))]
    for session in sessions[:5]:
        assert {ask(session) for _ in range(60)} == {200}
        assert ask(session) == 429
        if session:  # another way to write the same one is not another visitor
            assert ask(session.upper()) == 429
    assert ask(sessions[5]) == 429  # 300 from everybody together
    answer = no_database.get(STRATEGIES)
    assert answer.json()["error"]["code"] == "RATE_LIMITED"
    assert answer.json()["error"]["details"] == {"per_minute": 60, "retry_after_seconds": 20}
    assert answer.headers["Retry-After"] == "20"
    assert no_database.get("/healthz").status_code == 200


def test_limits_of_the_owner(owner: TestClient) -> None:
    owner.app.state.limiter = Limiter(lambda: 0.0)  # type: ignore[attr-defined]
    assert {owner.get(STRATEGIES).status_code for _ in range(300)} == {200}
    assert owner.get(STRATEGIES).status_code == 429


def test_a_new_minute() -> None:
    now = [59.5]
    limiter = Limiter(lambda: now[0])
    limiter.use({"one": 1, "all": 2})
    with pytest.raises(ApiError) as full:
        limiter.use({"one": 1, "all": 2})
    assert full.value.headers == {"Retry-After": "1"}
    limiter.use({"two": 1, "all": 2})  # the refused one was not counted
    now[0] = 60
    limiter.use({"one": 1, "all": 2})


# --- CORS


def test_only_our_web_may_ask(no_database: TestClient) -> None:
    ask = {
        "Access-Control-Request-Method": "GET",
        "Access-Control-Request-Headers": "x-demo-session",
    }
    ours, other = "http://127.0.0.1:3000", "http://example.com"
    answer = no_database.options(STRATEGIES, headers={"Origin": ours, **ask})
    assert (answer.status_code, answer.headers["access-control-allow-origin"]) == (200, ours)
    answer = no_database.options(STRATEGIES, headers={"Origin": other, **ask})
    assert "access-control-allow-origin" not in answer.headers
    answer = no_database.get(STRATEGIES, headers={"Origin": other})
    assert "access-control-allow-origin" not in answer.headers
    # A change is asked for first, and only our web gets a yes.
    for method in ("POST", "PUT", "DELETE"):
        change = {
            "Access-Control-Request-Method": method,
            "Access-Control-Request-Headers": "content-type,x-demo-session",
        }
        path = "/api/v1/families"
        answer = no_database.options(path, headers={"Origin": ours, **change})
        assert (answer.status_code, answer.headers["access-control-allow-origin"]) == (200, ours)
        assert method in answer.headers["access-control-allow-methods"]
        assert "content-type" in answer.headers["access-control-allow-headers"].lower()
        answer = no_database.options(path, headers={"Origin": other, **change})
        assert answer.status_code == 400
        assert "access-control-allow-origin" not in answer.headers
    patch = {"Access-Control-Request-Method": "PATCH"}
    assert no_database.options(STRATEGIES, headers={"Origin": ours, **patch}).status_code == 400
    with pytest.raises(StartupError, match="WEB_ORIGIN"):
        check_environment({"API_JWT_SECRET": "x" * 32, "WEB_ORIGIN": "*"})

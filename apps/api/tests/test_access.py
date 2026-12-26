"""Every route, found by itself: who may call it, what it shows, and if the answer is as declared.

A new route needs a line in REQUESTS and one of DEMO_AND_OWNER and OWNER_ONLY.
"""

import base64
import hashlib
import hmac
import json
import time
from typing import Any

import pytest
from app.auth.access import DEMO_AND_OWNER, OWNER_ONLY, current_caller
from app.main import create_app
from fastapi import FastAPI
from fastapi.routing import iter_route_contexts
from fastapi.testclient import TestClient
from jsonschema import Draft202012Validator

from apps.api.tests.conftest import MARKS

# No token is read here, and no market data is shown.
PUBLIC = {"/healthz", "/readyz", "/openapi.json", "/docs", "/docs/oauth2-redirect", "/redoc"}
V1 = "/api/v1"
# For each route: queries that together show everything it can show.
REQUESTS: dict[str, list[str]] = {
    f"{V1}/markets/heatmap": ["", *(f"?period={one}" for one in ("1d", "1w", "1m", "ytd"))],
    f"{V1}/instruments/search": ["?q=d&limit=50", "?q=zq", "?q=hiddenreal"],
    f"{V1}/instruments/{{instrument_id}}": [""],
    f"{V1}/instruments/{{instrument_id}}/prices": ["?indicators=ema50,rsi14,vol_ratio20"],
    f"{V1}/strategies": [""],
    f"{V1}/status/data": [""],
}
WITHOUT_DATA = {f"{V1}/strategies"}


def problems(app: FastAPI) -> list[str]:
    """Routes that do not say who may call them, or that have no example here."""
    found = []
    for route in iter_route_contexts(app.routes):
        if route.path in PUBLIC:
            continue
        named = [one for one in route.dependencies if one in (DEMO_AND_OWNER, OWNER_ONLY)]
        if len(named) != 1:
            found.append(f"{route.path}: names {len(named)} kinds of access")
        elif named == [DEMO_AND_OWNER] and route.path not in REQUESTS:
            found.append(f"{route.path}: has no line in REQUESTS")
    return found


@pytest.fixture
def app(monkeypatch: pytest.MonkeyPatch) -> FastAPI:
    monkeypatch.setenv("API_JWT_SECRET", "x" * 32)
    return create_app()


def test_every_route_says_who_may_call_it(app: FastAPI) -> None:
    paths = {route.path for route in iter_route_contexts(app.routes)}
    assert paths == PUBLIC | REQUESTS.keys()  # the walk really finds the routes
    assert problems(app) == []


def test_a_route_without_access_is_found(app: FastAPI) -> None:
    @app.get("/api/v1/forgotten")
    def forgotten() -> None: ...

    @app.get("/api/v1/hidden", include_in_schema=False, dependencies=[DEMO_AND_OWNER])
    def hidden() -> None: ...

    assert problems(app) == [
        "/api/v1/forgotten: names 0 kinds of access",
        "/api/v1/hidden: has no line in REQUESTS",
    ]


def urls(client: TestClient, ids: list[int]) -> list[tuple[str, str]]:
    return [
        (path, path.replace("{instrument_id}", str(number)) + query)
        for path, queries in REQUESTS.items()
        for query in queries
        for number in (ids if "{instrument_id}" in path else [0])
    ]


def ids_of(client: TestClient, word: str) -> list[int]:
    answer = client.get(f"{V1}/instruments/search?q={word}&limit=50").json()
    return [item["id"] for item in answer["data"]["items"]]


def marks_in(text: str) -> set[str]:
    return {mark for mark in MARKS if mark in text.lower()}


def test_the_demo_never_shows_real_data(demo: TestClient, owner: TestClient) -> None:
    real, simulated = ids_of(owner, "zq"), ids_of(demo, "dm0")
    assert len(real) == 5
    demo.app.state.limiter._used.clear()  # type: ignore[attr-defined]
    shown_to_owner: dict[str, set[str]] = {}
    for _, url in urls(demo, [*real, simulated[0]]):
        answer = demo.get(url)
        assert marks_in(answer.text) == set(), url
        if any(url.startswith(f"{V1}/instruments/{number}") for number in real):
            assert (answer.status_code, answer.json()["error"]["code"]) == (404, "NOT_FOUND"), url
            continue
        assert answer.status_code == 200, url
        meta = answer.json()["meta"]
        assert meta["is_demo"] is True
        assert set(meta["sources"]) <= {"synthetic"}
        assert meta["freshness"] in ("simulated", None)
    # The same requests do show these rows to the owner, so the test above can fail.
    for path, url in urls(owner, real[:1]):
        shown_to_owner.setdefault(path, set()).update(marks_in(owner.get(url).text))
    assert {path for path, marks in shown_to_owner.items() if marks} == (
        REQUESTS.keys() - WITHOUT_DATA
    )
    assert demo.get(f"{V1}/markets/heatmap?universe=SP500").status_code == 404


def test_the_owner_never_sees_the_demo(owner: TestClient, demo: TestClient) -> None:
    simulated = ids_of(demo, "dm0")[0]
    assert owner.get(f"{V1}/instruments/{simulated}").status_code == 404
    assert owner.get(f"{V1}/markets/heatmap?universe=DEMO").status_code == 404
    for _, url in urls(owner, ids_of(owner, "zqa")):
        text = owner.get(url).text
        assert "synthetic" not in text and "DM0" not in text, url
        assert owner.get(url).json()["meta"]["is_demo"] is False


# --- tokens


def good_token() -> str:
    """Signed with the secret of the API, for the owner, and not expired."""

    def part(content: dict[str, Any]) -> bytes:
        return base64.urlsafe_b64encode(json.dumps(content).encode()).rstrip(b"=")

    claims = {"sub": "1", "role": "owner", "iss": "web", "aud": "api", "exp": time.time() + 600}
    body = part({"alg": "HS256", "typ": "JWT"}) + b"." + part(claims)
    signature = base64.urlsafe_b64encode(hmac.digest(b"x" * 32, body, hashlib.sha256))
    return (body + b"." + signature.rstrip(b"=")).decode()


@pytest.mark.parametrize(
    "header", ["", "Bearer", "Bearer x", "Basic eDp4", "nonsense", f"Bearer {good_token()}"]
)
def test_every_token_is_refused_until_issue_25(demo: TestClient, header: str) -> None:
    """TEMPORARY: issue #25 adds the login and replaces this test. A good token of the owner is
    then accepted, and a good one of somebody else gets 403 OWNER_ONLY (spec 05, section 1)."""
    for _, url in urls(demo, [1]):
        answer = demo.get(url, headers={"Authorization": header})
        assert answer.status_code == 401, url
        assert answer.json()["error"]["code"] == "UNAUTHENTICATED"
    for url in ("/healthz", "/readyz"):  # these do not read it
        assert demo.get(url, headers={"Authorization": header}).status_code == 200


def test_no_setting_opens_the_real_data_until_issue_25(app: FastAPI) -> None:
    """TEMPORARY, like the test above: no request can be the owner."""
    assert app.dependency_overrides == {}
    assert "owner" not in current_caller.__code__.co_consts


def test_owner_only_routes(demo: TestClient, owner: TestClient) -> None:
    """There is none yet, so the test brings its own."""
    for client, status in ((demo, 401), (owner, 200)):
        client.app.get("/only", dependencies=[OWNER_ONLY])(lambda: {})  # type: ignore[attr-defined]
        assert client.get("/only").status_code == status


# --- OpenAPI


def test_answers_are_as_declared(demo: TestClient, owner: TestClient) -> None:
    schema = demo.get("/openapi.json").json()
    checked = set()

    def check(path: str, answer: Any) -> None:
        declared = schema["paths"][path]["get"]["responses"][str(answer.status_code)]
        form = {**declared["content"]["application/json"]["schema"], **{"$defs": {}}}
        form["components"] = schema["components"]
        assert form.get("$ref") or form.get("type"), path
        Draft202012Validator(form).validate(answer.json())
        checked.add((path, answer.status_code))

    for client in (demo, owner):
        ids = ids_of(client, "dm0" if client is demo else "zq")
        for path, url in urls(client, [ids[0], ids[-1]]):
            check(path, client.get(url))
            check(path, client.get(f"{url}{'&' if '?' in url else '?'}unknown=1"))
            if "{instrument_id}" in path:
                check(path, client.get(url.replace(f"/{ids[0]}", "/999999")))
    refused = {"Authorization": "x"}
    for path, url in urls(demo, [1]):
        check(path, demo.get(url, headers=refused))
        check(path, demo.get(url, headers={"X-Demo-Session": "x"}))
    for path in ("/healthz", "/readyz"):
        check(path, demo.get(path))
    for path in REQUESTS:
        assert {(path, 200), (path, 400), (path, 401), (path, 422)} <= checked
        # Objects are described down to their fields, and defaults are part of it.
        assert {"429", "500", "503"} <= schema["paths"][path]["get"]["responses"].keys()
    parameters = schema["paths"][f"{V1}/markets/heatmap"]["get"]["parameters"]
    assert {one["name"]: one["schema"].get("default") for one in parameters}["period"] == "1d"

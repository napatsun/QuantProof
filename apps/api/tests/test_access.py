"""Every route, found by itself: who may call it, what it shows, and if the answer is as declared.

A new route needs a line in REQUESTS and one of DEMO_AND_OWNER and OWNER_ONLY.
"""

import base64
import hashlib
import hmac
import json
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass, replace
from typing import Any
from uuid import UUID

import pytest
from app.auth.access import DEMO_AND_OWNER, OWNER_ONLY, current_caller
from app.main import create_app
from fastapi import FastAPI
from fastapi.routing import iter_route_contexts
from fastapi.testclient import TestClient
from jsonschema import Draft202012Validator
from sqlalchemy import Engine

from apps.api.tests.conftest import MARKS

# No token is read here, and no market data is shown.
PUBLIC = {
    f"GET {path}"
    for path in ("/healthz", "/readyz", "/openapi.json", "/docs", "/docs/oauth2-redirect", "/redoc")
}
V1 = "/api/v1"


@dataclass(frozen=True)
class Ids:
    """What one caller has: an instrument, and a family with a finished run and its checks."""

    instrument_id: int
    family_id: str
    run_id: str
    audit_id: str = str(UUID(int=3))
    simulation_id: str = str(UUID(int=4))

    @property
    def job_id(self) -> str:
        return self.run_id


def new_run(ids: Ids) -> dict[str, Any]:
    return {
        "family_id": ids.family_id,
        "strategy": "buy_hold",
        "instrument_id": ids.instrument_id,
        "params": {},
        "rf": {"annual": 0.02},
    }


def of_run(ids: Ids) -> dict[str, Any]:
    return {"run_id": ids.run_id, "paths": 100}


def of_instrument(ids: Ids) -> dict[str, Any]:
    return {"instrument_id": ids.instrument_id, "rf": {"annual": 0.02}, "target_price": 1.5}


ABOUT_AN_ID = (new_run, of_run, of_instrument)
TRADECHECK = f"POST {V1}/tradecheck"
CSV = b"date,equity\n2026-01-01,100\n2026-01-02,101\n2026-01-03,100\n"
type Body = Callable[[Ids], dict[str, Any]]
# For each route: queries and bodies that together show everything it can show.
REQUESTS: dict[str, list[tuple[str, Body | None]]] = {
    f"GET {V1}/markets/heatmap": [
        ("", None),
        *((f"?period={one}", None) for one in ("1d", "1w", "1m", "ytd")),
    ],
    f"GET {V1}/instruments/search": [
        ("?q=d&limit=50", None),
        ("?q=zq", None),
        ("?q=hiddenreal", None),
    ],
    f"GET {V1}/instruments/{{instrument_id}}": [("", None)],
    f"GET {V1}/instruments/{{instrument_id}}/prices": [
        ("?indicators=ema50,rsi14,vol_ratio20", None)
    ],
    f"GET {V1}/strategies": [("", None)],
    f"GET {V1}/status/data": [("", None)],
    f"GET {V1}/families": [("", None)],
    f"POST {V1}/families": [("", lambda ids: {"name": "new", "hypothesis": "h"})],
    f"PUT {V1}/families/{{family_id}}/external-trials": [("", lambda ids: {"external_trials": 3})],
    f"GET {V1}/backtests": [("?family_id={family_id}", None)],
    f"POST {V1}/backtests": [("", new_run)],
    f"POST {V1}/backtests/preview": [("", new_run)],
    f"GET {V1}/backtests/{{run_id}}": [("", None)],
    f"POST {V1}/backtests/{{run_id}}/walk-forward": [("", None)],
    f"GET {V1}/backtests/{{run_id}}/walk-forward": [("", None)],
    f"POST {V1}/backtests/{{run_id}}/sensitivity": [("", None)],
    f"GET {V1}/backtests/{{run_id}}/sensitivity": [("", None)],
    f"POST {V1}/backtests/{{run_id}}/audit": [("", lambda ids: {"paths": 1000, "seed": 7})],
    f"GET {V1}/audits": [("?backtest_id={run_id}", None)],
    f"GET {V1}/audits/{{audit_id}}": [("", None)],
    **{
        f"POST {V1}/montecarlo/{kind}": [("", of_run)]
        for kind in ("bootstrap", "permutation", "cost_stress", "synthetic")
    },
    f"POST {V1}/montecarlo/price": [("", of_instrument)],
    f"GET {V1}/montecarlo/{{simulation_id}}": [("", None)],
    TRADECHECK: [("", lambda ids: {"format": "equity", "n_tried": 1})],
    f"GET {V1}/jobs/{{job_id}}": [("", None)],
    f"DELETE {V1}/jobs/{{job_id}}": [("", None)],  # it is finished, so the answer is a conflict
}
FOR_THE_OWNER = {f"POST {V1}/families/{{family_id}}/hide"}
WITHOUT_DATA = {
    f"GET {V1}/strategies",
    f"POST {V1}/families",
    f"DELETE {V1}/jobs/{{job_id}}",
    TRADECHECK,
}


def routes(app: FastAPI) -> Iterator[tuple[str, Any]]:
    for route in iter_route_contexts(app.routes):
        for method in (route.methods or set()) - {"HEAD"}:
            yield f"{method} {route.path}", route


def problems(app: FastAPI) -> list[str]:
    """Routes that do not say who may call them, or that have no example here."""
    found = []
    for name, route in routes(app):
        if name in PUBLIC:
            continue
        named = [one for one in route.dependencies if one in (DEMO_AND_OWNER, OWNER_ONLY)]
        if len(named) != 1:
            found.append(f"{name}: names {len(named)} kinds of access")
        elif named == [DEMO_AND_OWNER] and name not in REQUESTS:
            found.append(f"{name}: has no line in REQUESTS")
        elif named == [OWNER_ONLY] and name not in FOR_THE_OWNER:
            found.append(f"{name}: has no line in FOR_THE_OWNER")
    return found


@pytest.fixture
def app(monkeypatch: pytest.MonkeyPatch) -> FastAPI:
    monkeypatch.setenv("API_JWT_SECRET", "x" * 32)
    return create_app()


def test_every_route_says_who_may_call_it(app: FastAPI) -> None:
    # the walk really finds the routes
    assert {name for name, _ in routes(app)} == PUBLIC | REQUESTS.keys() | FOR_THE_OWNER
    assert problems(app) == []


def test_a_route_without_access_is_found(app: FastAPI) -> None:
    @app.get("/api/v1/forgotten")
    def forgotten() -> None: ...

    @app.get("/api/v1/hidden", include_in_schema=False, dependencies=[DEMO_AND_OWNER])
    def hidden() -> None: ...

    @app.delete("/api/v1/strategies", dependencies=[DEMO_AND_OWNER])
    def another_method() -> None: ...

    assert problems(app) == [
        "GET /api/v1/forgotten: names 0 kinds of access",
        "GET /api/v1/hidden: has no line in REQUESTS",
        "DELETE /api/v1/strategies: has no line in REQUESTS",
    ]


def ids_of(client: TestClient, word: str) -> list[int]:
    answer = client.get(f"{V1}/instruments/search?q={word}&limit=50").json()
    return [item["id"] for item in answer["data"]["items"]]


def lab(client: TestClient, instrument_id: int) -> Ids:
    """Make a family with one finished run and all of its checks, through the API."""
    body = {"name": "Hiddenreal family", "hypothesis": "Hiddenreal idea"}
    if client.headers.get("X-Demo-Session"):
        body = {"name": "mine", "hypothesis": "mine"}
    family = client.post(f"{V1}/families", json=body).json()["data"]["id"]
    sent = client.post(f"{V1}/backtests", json=new_run(Ids(instrument_id, family, "")))
    assert sent.status_code == 202, sent.text
    client.app.state.worker.drain()  # type: ignore[attr-defined]
    run_id = sent.json()["data"]["job_id"]
    for name in ("walk-forward", "sensitivity", "audit"):
        sent = client.post(f"{V1}/backtests/{run_id}/{name}")
        assert sent.status_code == 202, sent.text
    client.app.state.worker.drain()  # type: ignore[attr-defined]
    audit_id = sent.json()["data"]["job_id"]
    sent = client.post(f"{V1}/montecarlo/bootstrap", json={"run_id": run_id, "paths": 100})
    assert sent.status_code == 202, sent.text
    client.app.state.worker.drain()  # type: ignore[attr-defined]
    return Ids(instrument_id, family, run_id, audit_id, sent.json()["data"]["job_id"])


def send(
    client: TestClient, name: str, suffix: str, body: Body | None, ids: Ids, **more: Any
) -> Any:
    """Any of REQUESTS, without the limits for each minute."""
    client.app.state.limiter._used.clear()  # type: ignore[attr-defined]
    method, path = name.split(" ")
    url = (path + suffix).format(
        instrument_id=ids.instrument_id,
        family_id=ids.family_id,
        run_id=ids.run_id,
        job_id=ids.job_id,
        audit_id=ids.audit_id,
        simulation_id=ids.simulation_id,
    )
    sent: dict[str, Any] = {"json": body(ids) if body else None}
    if name == TRADECHECK and body:
        sent = {"data": body(ids), "files": {"file": ("t.csv", CSV)}}
    answer = client.request(method, url, **sent, **more)
    if answer.status_code == 202:  # else the queue is full after five of them
        ended = client.delete(f"{V1}/jobs/{answer.json()['data']['job_id']}")
        assert ended.status_code == 200, ended.text
    return answer


def every_request() -> Iterator[tuple[str, str, Body | None]]:
    for name, examples in REQUESTS.items():
        for suffix, body in examples:
            yield name, suffix, body


def marks_in(text: str) -> set[str]:
    return {mark for mark in MARKS if mark in text.lower()}


def test_the_demo_never_shows_real_data(
    long_market: Engine, visitor: TestClient, owner: TestClient
) -> None:
    long = ids_of(owner, "zqlong")[0]
    his = lab(owner, long)
    real = [his, *(replace(his, instrument_id=n) for n in ids_of(owner, "zq") if n != long)]
    assert len(real) == 8
    own = lab(visitor, ids_of(visitor, "dm0")[0])
    for name, suffix, body in every_request():
        for ids in (*real, own):
            answer = send(visitor, name, suffix, body, ids)
            assert marks_in(answer.text) == set(), name
            about_an_id = "{" in name + suffix or body in ABOUT_AN_ID
            if ids is not own and about_an_id:
                assert (answer.status_code, answer.json()["error"]["code"]) == (404, "NOT_FOUND")
                continue
            if name.startswith("DELETE"):
                assert answer.status_code == 409
                continue
            assert answer.status_code in (200, 201, 202), name
            meta = answer.json()["meta"]
            assert meta["is_demo"] is True
            assert set(meta["sources"]) <= {"synthetic"}
            assert meta["freshness"] in ("simulated", None)
    # One id of the owner is enough for a 404, also with the other one of the visitor.
    for mixed in (
        replace(own, family_id=real[0].family_id),
        replace(own, instrument_id=real[0].instrument_id),
    ):
        for name in (f"POST {V1}/backtests", f"POST {V1}/backtests/preview"):
            assert send(visitor, name, "", new_run, mixed).status_code == 404
    # The same requests do show these rows to the owner, so the test above can fail.
    shown = {
        name for name, *rest in every_request() if marks_in(send(owner, name, *rest, real[0]).text)
    }
    assert shown == REQUESTS.keys() - WITHOUT_DATA
    assert visitor.get(f"{V1}/markets/heatmap?universe=SP500").status_code == 404


def test_the_owner_never_sees_the_demo(
    long_market: Engine, owner: TestClient, visitor: TestClient
) -> None:
    simulated = lab(visitor, ids_of(visitor, "dm0")[0])
    own = lab(owner, ids_of(owner, "zqlong")[0])
    for name, suffix, body in every_request():
        if "{" in name + suffix or body in ABOUT_AN_ID:
            assert send(owner, name, suffix, body, simulated).status_code == 404, name
        answer = send(owner, name, suffix, body, own)
        assert "synthetic" not in answer.text and "DM0" not in answer.text, name
        assert name.startswith("DELETE") or answer.json()["meta"]["is_demo"] is False
    assert owner.get(f"{V1}/markets/heatmap?universe=DEMO").status_code == 404
    (hide,) = FOR_THE_OWNER
    assert send(owner, hide, "", None, simulated).status_code == 404
    assert send(visitor, hide, "", None, simulated).status_code == 401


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
    nothing = Ids(1, str(UUID(int=1)), str(UUID(int=2)))
    for name, suffix, body in (*every_request(), *((one, "", None) for one in FOR_THE_OWNER)):
        answer = send(demo, name, suffix, body, nothing, headers={"Authorization": header})
        assert answer.status_code == 401, name
        assert answer.json()["error"]["code"] == "UNAUTHENTICATED"
    for url in ("/healthz", "/readyz"):  # these do not read it
        assert demo.get(url, headers={"Authorization": header}).status_code == 200


def test_no_setting_opens_the_real_data_until_issue_25(app: FastAPI) -> None:
    """TEMPORARY, like the test above: no request can be the owner."""
    assert app.dependency_overrides == {}
    assert "owner" not in current_caller.__code__.co_consts


def test_owner_only_routes(demo: TestClient, owner: TestClient) -> None:
    for client, status in ((demo, 401), (owner, 200)):
        client.app.get("/only", dependencies=[OWNER_ONLY])(lambda: {})  # type: ignore[attr-defined]
        assert client.get("/only").status_code == status


# --- OpenAPI


def test_answers_are_as_declared(visitor: TestClient, owner: TestClient) -> None:
    schema = visitor.get("/openapi.json").json()
    checked = set()

    def check(name: str, answer: Any) -> None:
        method, path = name.split(" ")
        declared = schema["paths"][path][method.lower()]["responses"][str(answer.status_code)]
        form = {**declared["content"]["application/json"]["schema"], **{"$defs": {}}}
        form["components"] = schema["components"]
        assert form.get("$ref") or form.get("type"), name
        Draft202012Validator(form).validate(answer.json())
        checked.add((name, answer.status_code))

    nothing = Ids(999999, str(UUID(int=1)), str(UUID(int=2)))
    everything = [*every_request(), *((one, "", None) for one in FOR_THE_OWNER)]
    for client, word in ((visitor, "dm0"), (owner, "zq")):
        numbers = ids_of(client, word)
        own = lab(client, numbers[0])
        for name, suffix, body in everything:
            for ids in (replace(own, instrument_id=numbers[-1]), own, nothing):
                check(name, send(client, name, suffix, body, ids))
            more = f"{suffix}{'&' if '?' in suffix else '?'}unknown=1"
            check(name, send(client, name, more, body, own))
            if body:
                check(name, send(client, name, suffix, lambda ids: {"unknown": 1}, own))
    for name, suffix, body in everything:
        check(name, send(visitor, name, suffix, body, nothing, headers={"Authorization": "x"}))
        check(name, send(visitor, name, suffix, body, nothing, headers={"X-Demo-Session": "x"}))
    for path in ("/healthz", "/readyz"):
        check(f"GET {path}", visitor.get(path))
    for name in (*REQUESTS, *FOR_THE_OWNER):
        found = {status for one, status in checked if one == name}
        assert {400, 401, 422} <= found and found & {200, 201, 202, 409}, name
        # Objects are described down to their fields, and defaults are part of it.
        method, path = name.split(" ")
        declared = schema["paths"][path][method.lower()]["responses"].keys()
        assert {"429", "500", "503"} <= declared
    parameters = schema["paths"][f"{V1}/markets/heatmap"]["get"]["parameters"]
    assert {one["name"]: one["schema"].get("default") for one in parameters}["period"] == "1d"
    fields = schema["components"]["schemas"]["BacktestRequest"]["properties"]
    assert fields["seed"]["default"] == 42
    assert (
        schema["components"]["schemas"]["NewFamily"]["properties"]["external_trials"]["default"]
        == 0
    )

"""The five simulations (spec 05, section 4.3; 07, section 6)."""

import json
from datetime import timedelta
from pathlib import Path
from typing import Any

import pytest
from app.db.jobs import MONTE_CARLO
from app.services import montecarlo, requests
from app.services.requests import Limits
from fastapi.testclient import TestClient
from quanttouchstone.audit import simulated
from sqlalchemy import Engine, text

from apps.api.tests.lab import (
    OTHER,
    ask,
    change,
    codes,
    drain,
    error,
    family,
    n_trials,
    number,
    request,
    run,
    sizes,
)
from pipelines.cli import main
from pipelines.jobs import cli

OF_A_RUN = ("bootstrap", "permutation", "cost_stress", "synthetic")
GRID = {"fast": [18, 20, 22], "slow": [90, 100, 110]}
QUICK = {"paths": 200}
SMALL = {"synthetic": {"paths": 100, "markets": 10}}
NOBODY = "00000000-0000-4000-8000-000000000009"


@pytest.fixture(params=["demo", "owner"])
def anyone(request: pytest.FixtureRequest, long_market: Engine) -> TestClient:
    client: TestClient = request.getfixturevalue("visitor" if request.param == "demo" else "owner")
    return client


def is_demo(client: TestClient) -> bool:
    return "X-Demo-Session" in client.headers


def item(client: TestClient) -> int:
    return number(client, "DM01" if is_demo(client) else "ZQLONG")


def simulate(client: TestClient, kind: str, body: dict[str, Any]) -> Any:
    sent = ask(client, "POST", f"/montecarlo/{kind}", 202, body)
    drain(client)
    job = ask(client, "GET", f"/jobs/{sent['data']['job_id']}")["data"]
    assert (job["status"], job["resource_id"]) == ("succeeded", job["id"]), job
    return ask(client, "GET", f"/montecarlo/{job['id']}")


def price(client: TestClient, **changes: Any) -> dict[str, Any]:
    return {"instrument_id": item(client), "paths": 200, "horizon_days": 5, **changes}


def last_close(engine: Engine, instrument_id: int) -> float:
    query = "SELECT close FROM prices_daily WHERE instrument_id = :id ORDER BY date DESC LIMIT 1"
    with engine.connect() as connection:
        return float(connection.execute(text(query), {"id": instrument_id}).scalar_one())


def test_every_kind_about_a_run(anyone: TestClient, long_market: Engine) -> None:
    one = family(anyone)
    done = run(anyone, request(one, item(anyone), grid=GRID))["data"]["id"]
    tried, before = n_trials(anyone, one), sizes(long_market)
    for kind in OF_A_RUN:
        found = simulate(anyone, kind, {"run_id": done, **QUICK, **SMALL.get(kind, {})})
        data, result = found["data"], found["data"]["result"]
        assert (data["kind"], data["run_id"], result["kind"]) == (kind, done, kind)
        assert (result["seed"], result["code_version"] != "") == (42, True)
        assert found["meta"]["is_demo"] is is_demo(anyone)
        assert found["meta"]["sources"] == (
            ["synthetic"] if is_demo(anyone) else ["alpaca", "us_treasury", "wikipedia"]
        )
        # The two that are about choosing say among how many configs.
        assert result.get("configs") == (9 if kind in ("permutation", "synthetic") else None)
        if kind == "synthetic":
            assert sum(result["verdicts"].values()) == pytest.approx(1)
            assert result["markets"] == 10
    after = sizes(long_market)
    assert n_trials(anyone, one) == tried  # none of them is a trial
    assert {name for name in after if after[name] != before[name]} == {"jobs"}


def test_the_same_numbers_as_the_core(owner: TestClient, long_market: Engine) -> None:
    """And a second time, the same again."""
    done = run(owner, request(family(owner), item(owner)))["data"]
    body = {"run_id": done["id"], **QUICK, "seed": 7}
    first, second = (simulate(owner, "bootstrap", body)["data"]["result"] for _ in range(2))
    assert first == second
    assert first["data_hash"] == done["data_hash"]
    assert first["max_drawdown"]["p5"] <= first["max_drawdown"]["p95"] <= 0
    level = simulate(owner, "bootstrap", {**body, "drawdown_level": -0.01})["data"]["result"]
    assert level["drawdown_probability"] >= first["drawdown_probability"]
    assert level["drawdown_level"] == -0.01


def test_a_price(anyone: TestClient, long_market: Engine) -> None:
    start = last_close(long_market, item(anyone))
    found = simulate(anyone, "price", price(anyone, target_price=start * 1.02))
    data, result = found["data"], found["data"]["result"]
    assert (data["run_id"], data["instrument_id"]) == (None, item(anyone))
    assert (result["start_price"], result["note"]) == (start, "SIMULATION_NOT_FORECAST")
    assert result["target_price"] == start * 1.02
    for model in ("gbm", "bootstrap"):
        shown = result[model]
        assert all(len(line) == 6 and line[0] == start for line in shown["fan"].values())
        assert 0 <= shown["close_above_probability"] <= shown["touch_probability"] <= 1
    assert result["rf"] == ({"annual": 0.02} if is_demo(anyone) else {"series": "UST13W"})
    assert data["notes"] == {}
    # Without a target there is nothing to reach, and each empty value says so.
    plain = simulate(anyone, "price", price(anyone, mu={"mode": "custom", "annual": 0.1}))["data"]
    assert (plain["result"]["mu"], plain["result"]["rf"]) == (0.1, None)
    assert {name: note["empty"] for name, note in plain["notes"].items()} == {
        name: "NO_TARGET"
        for name in (
            "target_price",
            *(f"{m}.{n}" for m in ("gbm", "bootstrap") for n in montecarlo_probabilities()),
        )
    }
    with long_market.connect() as connection:
        rows = connection.execute(
            text("SELECT expires_at, created_at FROM jobs WHERE kind = 'price'")
        ).all()
    for row in rows:
        lives = row.expires_at and row.expires_at - row.created_at
        if is_demo(anyone):
            assert timedelta(hours=23, minutes=59) < lives <= timedelta(hours=24)
        else:
            assert lives is None


def montecarlo_probabilities() -> tuple[str, str]:
    return ("close_above_probability", "touch_probability")


def test_what_a_price_refuses(
    owner: TestClient, long_market: Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    def refused(**changes: Any) -> Any:
        return error(owner, "POST", "/montecarlo/price", 422, price(owner, **changes))

    monkeypatch.delenv("RF_THB_ANNUAL", raising=False)
    thai = number(owner, "ZQTHAI")
    assert refused(instrument_id=thai) == ("RF_REQUIRED", {"currency": "THB"})
    assert refused(instrument_id=number(owner, "ZQA")) == (
        "INSUFFICIENT_DATA",
        {"days": 4, "days_required": 252},
    )
    now = {"fields": [{"field": "body.target_price", "problem": "same_as_the_price_now"}]}
    assert refused(target_price=last_close(long_market, item(owner))) == ("VALIDATION", now)
    for wrong in (
        {"rf": {"annual": 0.01}, "mu": {"mode": "historical"}},
        {"mu": {"mode": "custom"}},
        {"mu": {"mode": "rf", "annual": 0.1}},
        {"horizon_days": 253},
        {"horizon_days": 4},
        {"lookback_days": 251},
        {"lookback_days": 2521},
        {"target_price": 0},
        {"paths": 99},
    ):
        assert refused(**wrong)[0] == "VALIDATION", wrong
    # A rate that is too old is not used in silence.
    change(long_market, "DELETE FROM rates_daily WHERE date > '2025-06-01'")
    assert refused() == ("INSUFFICIENT_DATA", {"series": "UST13W"})
    assert ask(owner, "POST", "/montecarlo/price", 202, price(owner, mu={"mode": "historical"}))


def test_a_target_that_the_price_reached_while_the_job_waited(
    owner: TestClient, long_market: Engine
) -> None:
    sent = ask(owner, "POST", "/montecarlo/price", 202, price(owner, target_price=1234.5))
    change(
        long_market,
        "INSERT INTO prices_daily VALUES (:id, '2026-12-21', 1234.5, 1234.5, 1234.5, 1234.5, "
        "1234.5, 1, 'alpaca')",
        id=item(owner),
    )
    drain(owner)
    job = ask(owner, "GET", f"/jobs/{sent['data']['job_id']}")["data"]
    assert (job["status"], job["error_code"]) == ("failed", "VALIDATION")


def test_who_may_see_it(visitor: TestClient, owner: TestClient, long_market: Engine) -> None:
    done = run(visitor, request(family(visitor), item(visitor)))["data"]["id"]
    ids = [
        simulate(visitor, "bootstrap", {"run_id": done, **QUICK})["data"]["id"],
        simulate(visitor, "price", price(visitor))["data"]["id"],
    ]
    his = simulate(owner, "price", price(owner))["data"]["id"]
    not_ready = ask(visitor, "POST", "/montecarlo/bootstrap", 202, {"run_id": done, **QUICK})
    for client, missing in ((visitor, his), (owner, ids[0]), (owner, ids[1]), (visitor, done)):
        assert error(client, "GET", f"/montecarlo/{missing}", 404) == ("NOT_FOUND", {})
    waiting = f"/montecarlo/{not_ready['data']['job_id']}"
    assert error(visitor, "GET", waiting, 404) == ("NOT_FOUND", {})
    visitor.headers["X-Demo-Session"] = OTHER
    for one in ids:
        assert error(visitor, "GET", f"/montecarlo/{one}", 404) == ("NOT_FOUND", {})
    assert error(visitor, "POST", "/montecarlo/bootstrap", 404, {"run_id": done})
    del visitor.headers["X-Demo-Session"]
    assert error(visitor, "POST", "/montecarlo/price", 400, price(owner))[0] == "BAD_REQUEST"


def test_a_visitor_of_hosted_needs_a_ticket(
    visitor: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("RUN_MODE", "hosted")
    for kind in OF_A_RUN:
        assert error(visitor, "POST", f"/montecarlo/{kind}", 401, {"run_id": NOBODY})
    assert error(visitor, "POST", "/montecarlo/price", 401, price(visitor))


def test_a_short_run_has_reasons(owner: TestClient, long_market: Engine) -> None:
    """A few days are enough for a run. No kind breaks on them, and nothing is just empty."""
    body = request(family(owner), item(owner), start="2026-03-23", end="2026-03-31")
    done = run(owner, body)["data"]["id"]
    for kind in OF_A_RUN:
        sent = {"run_id": done, "paths": 100, **SMALL.get(kind, {})}
        found = simulate(owner, kind, sent)["data"]
        empty = {name for name, value in found["result"].items() if value is None}
        assert empty == set(found["notes"]), kind
        reasons = {note["empty"] for note in found["notes"].values()}
        assert reasons <= {"TOO_FEW_DAYS", "NOT_DEFINED", "TOO_FEW_SHIFTS", "NO_TRADES"}


# --- limits


def test_the_limits_of_the_paths(
    owner: TestClient, long_market: Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    done = run(owner, request(family(owner), item(owner)))["data"]["id"]
    for mode, limit in (("local", 10_000), ("hosted", 2000)):
        monkeypatch.setenv("RUN_MODE", mode)
        for kind in MONTE_CARLO:
            body = {"run_id": done} if kind in OF_A_RUN else price(owner)
            code, details = error(
                owner, "POST", f"/montecarlo/{kind}", 422, {**body, "paths": limit + 1}
            )
            assert (code, details["max_paths"]) == ("LIMIT_EXCEEDED", limit)
            assert f"qts mc run --kind {kind} --json" in details["command"]
            assert "--demo" not in details["command"]
    # Without a number, `hosted` takes its own one.
    ask(owner, "POST", "/montecarlo/bootstrap", 202, {"run_id": done})
    ask(owner, "POST", "/montecarlo/synthetic", 202, {"run_id": done})
    with long_market.connect() as connection:
        query = "SELECT request->>'paths', request->>'markets' FROM jobs WHERE status = 'queued'"
        assert set(map(tuple, connection.execute(text(query)))) == {("2000", None), ("1000", "20")}


def test_the_limit_of_the_time(
    owner: TestClient, long_market: Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The answer says how many markets fit into the time, for this run."""
    done = run(owner, request(family(owner), item(owner), grid=GRID))["data"]
    path, body = "/montecarlo/synthetic", {"run_id": done["id"], "markets": 200}
    one = montecarlo.seconds_for_a_market(9, done["metrics"]["n_obs"] + 1, 1000)
    limits = Limits(2000, 2520, 10_000, 200, one * 30.5)
    monkeypatch.setattr(requests, "LOCAL", limits)
    code, details = error(owner, "POST", path, 422, body)
    assert code == "LIMIT_EXCEEDED"
    command = details.pop("command")
    assert "qts mc run --kind synthetic" in command and '"markets":200' in command
    assert details == {
        "max_seconds": round(one * 30.5),
        "estimated_seconds": pytest.approx(200 * one, abs=1),
        "max_markets": 30,
    }
    ask(owner, "POST", path, 202, {**body, "markets": 30})
    assert error(owner, "POST", path, 422, {**body, "markets": 31})[1]["max_markets"] == 30
    # The default is not made smaller in silence either.
    assert error(owner, "POST", path, 422, {"run_id": done["id"]})[1]["max_markets"] == 30
    # Not even the smallest number fits.
    monkeypatch.setattr(requests, "LOCAL", Limits(2000, 2520, 10_000, 200, one * 9.9))
    details = error(owner, "POST", path, 422, {**body, "markets": 10})[1]
    assert (details["reason"], details["min_markets"]) == ("only_in_cli", 10)
    assert "max_markets" not in details and "qts mc run" in details["command"]
    # And never more than the number of the spec, however fast it is.
    monkeypatch.setattr(requests, "LOCAL", Limits(2000, 2520, 10_000, 200, 1e9))
    assert error(owner, "POST", path, 422, {**body, "markets": 201})[1]["max_markets"] == 200


# --- cancel


def test_a_cancel_works_inside_of_a_market(
    visitor: TestClient, mixed_database: Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    done = run(visitor, request(family(visitor), item(visitor)))["data"]["id"]
    sent = ask(visitor, "POST", "/montecarlo/synthetic", 202, {"run_id": done, "markets": 50})
    job = sent["data"]["job_id"]
    started, ended = [], []
    real = simulated.audit_best

    def audit(*arguments: Any, **named: Any) -> Any:
        started.append(1)
        if len(started) == 2:
            ask(visitor, "DELETE", f"/jobs/{job}")
        report = real(*arguments, **named)
        ended.append(1)
        return report

    monkeypatch.setattr(simulated, "audit_best", audit)
    drain(visitor)
    assert (len(started), len(ended)) == (2, 1)  # not to the end of the second one
    assert ask(visitor, "GET", f"/jobs/{job}")["data"]["status"] == "cancelled"
    with mixed_database.connect() as connection:
        query = text("SELECT result FROM jobs WHERE id = :id")
        assert connection.execute(query, {"id": job}).scalar_one() is None


# --- purge


@pytest.fixture
def purge(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Any:
    monkeypatch.setattr(cli, "ROOT", tmp_path)
    return lambda *more: main(["purge", "--source", "alpaca", *more])


def test_what_a_purge_leaves(
    owner: TestClient, long_market: Engine, purge: Any, capsys: pytest.CaptureFixture[str]
) -> None:
    done = run(owner, request(family(owner), item(owner)))["data"]["id"]
    kept = {
        kind: simulate(owner, kind, {"run_id": done, "paths": 100, **SMALL.get(kind, {})})["data"]
        for kind in OF_A_RUN
    }
    secret = 987.654321
    kept["price"] = simulate(owner, "price", price(owner, target_price=secret))["data"]
    # One that waits: its target goes too, so it must not run without it.
    waits = ask(owner, "POST", "/montecarlo/price", 202, price(owner, target_price=secret))
    capsys.readouterr()
    assert purge("--dry-run") == 0
    assert "jobs: 6 (emptied" in capsys.readouterr().out
    assert purge("--yes") == 0
    for kind, before in kept.items():
        found = ask(owner, "GET", f"/montecarlo/{before['id']}")["data"]
        assert found == {
            **before,
            "result": None,
            "notes": {"result": {"empty": "PURGED", "warnings": []}},
        }, kind
    # Also if there are prices again.
    change(
        long_market,
        "INSERT INTO prices_daily SELECT n.id, p.date, p.open, p.high, p.low, p.close, "
        "p.adj_close, p.volume, 'alpaca' FROM prices_daily p JOIN instruments d "
        "ON d.id = p.instrument_id AND d.symbol = 'DM01', instruments n WHERE n.symbol = 'ZQLONG'",
    )
    drain(owner)
    job = ask(owner, "GET", f"/jobs/{waits['data']['job_id']}")["data"]
    assert (job["status"], job["error_code"]) == ("failed", "INSUFFICIENT_DATA")
    with long_market.connect() as connection:
        rows = connection.execute(text("SELECT t::text FROM jobs t")).scalars()
        assert "987.65" not in " ".join(rows)


def test_nothing_of_a_real_price_is_in_the_request(owner: TestClient, long_market: Engine) -> None:
    """`qts purge` keeps the request, without the target."""
    ask(owner, "POST", "/montecarlo/price", 202, price(owner, target_price=1.5))
    with long_market.connect() as connection:
        sent = connection.execute(text("SELECT request FROM jobs")).scalar_one()
    assert set(sent) == {
        *("instrument_id", "horizon_days", "lookback_days", "with_target", "target_price", "mu"),
        *("rf", "paths", "seed", "seconds", "warnings"),
    }
    assert str(last_close(long_market, item(owner))) not in json.dumps(sent)


def test_warnings_of_the_family(owner: TestClient, long_market: Engine) -> None:
    """Runs that wait would change what the two about choosing compare."""
    one = family(owner)
    done = run(owner, request(one, item(owner)))["data"]["id"]
    ask(owner, "POST", "/backtests", 202, request(one, item(owner), grid=GRID))
    for kind, expected in (("permutation", ["JOBS_PENDING"]), ("bootstrap", [])):
        sent = ask(owner, "POST", f"/montecarlo/{kind}", 202, {"run_id": done, **QUICK})
        assert codes(sent) == expected


def test_a_hidden_family(owner: TestClient, long_market: Engine) -> None:
    one = family(owner)
    done = run(owner, request(one, item(owner)))["data"]["id"]
    ask(owner, "POST", f"/families/{one}/hide")
    for kind in OF_A_RUN:
        found = error(owner, "POST", f"/montecarlo/{kind}", 409, {"run_id": done})
        assert found == ("CONFLICT", {"reason": "family_is_hidden"})

"""Audits, walk-forward and sensitivity (spec 04, section 5; 05, sections 3 and 6; 07; 12)."""

import json
from collections.abc import Callable, Mapping
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from app.db import queue
from app.db.jobs import DemoWriter
from app.db.market import read_market
from app.services import inputs
from app.services.inputs import WatchedMarket
from fastapi.testclient import TestClient
from quanttouchstone.audit import report as core
from quanttouchstone.audit.gates import GATES
from quanttouchstone.backtest import US_COSTS, Costs, validation
from quanttouchstone.backtest.configs import Config, comparison_group, neighbours
from quanttouchstone.backtest.trials import MemoryLedger, record_trials
from sqlalchemy import Engine, text

from apps.api.tests.lab import (
    OF_OWNER,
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
from pipelines.jobs.purge import EMPTIED

GRID = {"fast": [18, 20, 22], "slow": [90, 100, 110]}
NEIGHBOUR = {"fast": 24, "slow": 120}  # +20% and +20% from 20/100
QUICK = {"paths": 1000}
CHECKS = ("walk-forward", "sensitivity")


@pytest.fixture(params=["demo", "owner"])
def anyone(request: pytest.FixtureRequest, long_market: Engine) -> TestClient:
    """The rules are the same for both."""
    client: TestClient = request.getfixturevalue("visitor" if request.param == "demo" else "owner")
    return client


def is_demo(client: TestClient) -> bool:
    return "X-Demo-Session" in client.headers


def item(client: TestClient) -> int:
    return number(client, "DM01" if is_demo(client) else "ZQLONG")


def start(client: TestClient, run_id: str, kind: str = "audit", body: Any = None) -> Any:
    """Put it in the queue. The answer has the id of the job."""
    if kind == "audit" and body is None:
        body = QUICK
    return ask(client, "POST", f"/backtests/{run_id}/{kind}", 202, body)


def finish(client: TestClient, sent: Any, status: str = "succeeded") -> Any:
    drain(client)
    job = ask(client, "GET", f"/jobs/{sent['data']['job_id']}")["data"]
    assert job["status"] == status, job
    return job


def audit(client: TestClient, run_id: str, body: Any = None) -> Any:
    job = finish(client, start(client, run_id, "audit", body))
    assert job["resource_id"] == job["id"]
    return ask(client, "GET", f"/audits/{job['id']}")


def move_prices(engine: Engine, client: TestClient) -> None:
    symbol = "DM01" if is_demo(client) else "ZQLONG"
    change(
        engine,
        "UPDATE prices_daily SET adj_close = adj_close * 0.99 WHERE instrument_id = "
        "(SELECT id FROM instruments WHERE symbol = :symbol)",
        symbol=symbol,
    )


def config_of(shown: Mapping[str, Any]) -> Config:
    rate = shown["rf"]
    return Config(
        shown["strategy"],
        shown["params"],
        (shown["instrument_id"],),
        shown["start"],
        shown["end"],
        Costs(**shown["costs"]),
        rate.get("series", rate.get("annual")),
    )


def plain(value: Any) -> Any:
    return json.loads(json.dumps(value))


# --- the results are those of the core


def test_an_audit_is_the_one_of_the_core(anyone: TestClient, long_market: Engine) -> None:
    one = family(anyone, external=2)
    done = run(anyone, request(one, item(anyone), grid=GRID))["data"]
    sent = start(anyone, done["id"], "audit", {"paths": 1500, "seed": 7})
    assert sent["data"]["estimated_seconds"] >= 1 and codes(sent) == []
    job = finish(anyone, sent)
    assert (job["kind"], job["resource_id"]) == ("audit", job["id"])
    answer = ask(anyone, "GET", f"/audits/{job['id']}")
    found = answer["data"]

    with long_market.connect() as connection:
        market = read_market(connection, done["instrument_id"])
    base = config_of(done)
    group = [replace(base, params=one["params"]) for one in done["configs"]]
    ledger = MemoryLedger(2)
    record_trials(ledger, group, market)
    markets = {market.instrument_id: market}
    expected = plain(core.audit(base, ledger, markets, seed=7, rounds=1500).as_dict())
    expected["config"]["external_trials"] = 2
    assert {name: found[name] for name in expected} == expected
    assert (found["n_trials"], len(found["gates"])) == (11, 8)
    assert (found["run_id"], found["family_id"]) == (done["id"], one)
    meta = answer["meta"]
    assert (meta["as_of"], meta["warnings"]) == (done["end"], [])
    assert meta["freshness"] == ("simulated" if is_demo(anyone) else "eod")
    assert meta["sources"] == (
        ["synthetic"] if is_demo(anyone) else ["alpaca", "us_treasury", "wikipedia"]
    )
    listed = ask(anyone, "GET", f"/audits?backtest_id={done['id']}")["data"]
    assert listed["next_cursor"] is None
    names = ("id", "run_id", "verdict", "n_trials", "created_at")
    assert listed["items"] == [{name: found[name] for name in names}]


def test_the_checks_are_those_of_the_core(anyone: TestClient, long_market: Engine) -> None:
    done = run(anyone, request(family(anyone), item(anyone), grid=GRID))["data"]
    before = n_trials(anyone, done["family_id"])
    for kind in CHECKS:
        sent = start(anyone, done["id"], kind)
        job = finish(anyone, sent)
        assert (job["kind"], job["resource_id"]) == (kind.replace("-", "_"), done["id"])
    assert n_trials(anyone, done["family_id"]) == before  # neither is a trial

    with long_market.connect() as connection:
        market = read_market(connection, done["instrument_id"])
    base = config_of(done)
    group = [replace(base, params=one["params"]) for one in done["configs"]]
    walked = validation.walk_forward(comparison_group(base, group), market)
    answer = ask(anyone, "GET", f"/backtests/{done['id']}/walk-forward")
    found = answer["data"]["result"]
    assert (found["configs"], len(found["folds"])) == (9, 6)
    for name in ("sharpe", "mean_train_sharpe", "efficiency", "cash_folds", "unused_days"):
        assert found[name] == getattr(walked, name), name
    for shown, fold in zip(found["folds"], walked.folds, strict=True):
        assert fold.config is not None
        assert shown == {
            "train_start": fold.train_start.date().isoformat(),
            "train_end": fold.train_end.date().isoformat(),
            "test_start": fold.test_start.date().isoformat(),
            "test_end": fold.test_end.date().isoformat(),
            "choice": {"strategy": "sma_cross", "params": dict(fold.config.params)},
            "train_sharpe": fold.train_sharpe,
            "test_sharpe": fold.test_sharpe,
        }
    cash = sum(fold.test_sharpe is None for fold in walked.folds)  # it held nothing for 126 days
    note = {"empty": "NOT_DEFINED", "folds": cash, "warnings": []}
    assert answer["data"]["notes"] == ({"folds.test_sharpe": note} if cash else {})
    assert codes(answer) == []

    around = validation.sensitivity(base, market)
    answer = ask(anyone, "GET", f"/backtests/{done['id']}/sensitivity")
    found = answer["data"]["result"]
    assert found["sharpe"] == pytest.approx(done["metrics"]["sharpe"])
    assert found["neighbours"] == [
        {"params": dict(one.config.params), "sharpe": one.sharpe} for one in around.neighbours
    ]
    assert len(found["neighbours"]) == 24
    assert (found["positive"], found["dropped"]) == (around.positive, 0)
    assert answer["data"]["notes"] == {}


def test_empty_values_have_a_reason(visitor: TestClient, mixed_database: Engine) -> None:
    with mixed_database.connect() as connection:
        days = list(
            connection.execute(
                text(
                    "SELECT date::text FROM prices_daily p JOIN instruments i "
                    "ON i.id = p.instrument_id AND i.symbol = 'DM01' ORDER BY date"
                )
            ).scalars()
        )
    body = request(family(visitor), item(visitor), start=days[-40], end=days[-1])
    short = run(visitor, body)["data"]["id"]
    for kind in CHECKS:
        finish(visitor, start(visitor, short, kind))
    walked = ask(visitor, "GET", f"/backtests/{short}/walk-forward")["data"]
    assert (walked["result"]["folds"], walked["result"]["unused_days"]) == ([], 40)
    assert {name: note["empty"] for name, note in walked["notes"].items()} == dict.fromkeys(
        ("sharpe", "mean_train_sharpe", "efficiency"), "NO_FOLDS"
    )
    around = ask(visitor, "GET", f"/backtests/{short}/sensitivity")["data"]
    assert around["notes"]["sharpe"]["empty"] == "TOO_FEW_DAYS"
    assert around["notes"]["neighbours.sharpe"] == {
        "empty": "TOO_FEW_DAYS",
        "neighbours": 24,
        "warnings": [],
    }
    # A strategy without parameters has no neighbours, and one that never buys has no Sharpe ratio.
    holding = run(visitor, body | {"strategy": "buy_hold", "params": {}})["data"]["id"]
    finish(visitor, start(visitor, holding, "sensitivity"))
    around = ask(visitor, "GET", f"/backtests/{holding}/sensitivity")["data"]
    assert around["result"]["neighbours"] == []
    assert around["notes"]["positive_share"]["empty"] == "NO_NEIGHBOURS"
    gates = {gate["id"]: gate for gate in audit(visitor, short)["data"]["gates"]}
    assert all(gate["reason_key"] for gate in gates.values() if gate["status"] != "pass")


# --- N


@pytest.mark.parametrize("kind", ["audit", "sensitivity"])
def test_from_9_to_25(anyone: TestClient, long_market: Engine, kind: str) -> None:
    """The example of spec 12, section 5."""
    one, instrument = family(anyone), item(anyone)
    grid = request(one, instrument, grid=GRID)
    done = run(anyone, grid)["data"]["id"]
    finish(anyone, start(anyone, done, kind))
    assert n_trials(anyone, one) == 9

    def preview(body: Any) -> Any:
        answer = ask(anyone, "POST", "/backtests/preview", 200, body)
        names = ("n_trials_now", "trials_to_add", "trials_from_sensitivity")
        return tuple(answer["data"][name] for name in names), answer["meta"]["warnings"]

    assert preview(grid) == ((9, 0, 0), [])
    run(anyone, grid)
    move_prices(long_market, anyone)
    run(anyone, grid)
    assert n_trials(anyone, one) == 9

    body = request(one, instrument, params=NEIGHBOUR)
    counted = [{"code": "SENSITIVITY_COUNTED", "args": {"trials": 15}}]
    assert preview(body) == ((9, 16, 15), counted)
    sent = ask(anyone, "POST", "/backtests", 202, body)
    assert sent["meta"]["warnings"] == counted
    assert finish(anyone, sent)["progress"] == 1
    assert n_trials(anyone, one) == 25
    # Only what was asked for is in the result. The others are only counted.
    shown = ask(anyone, "GET", f"/backtests/{sent['data']['job_id']}")["data"]
    assert [config["params"] for config in shown["configs"]] == [NEIGHBOUR]
    # And never again: not the same, and not another neighbour of the same run.
    for params in (NEIGHBOUR, {"fast": 16, "slow": 80}):
        body = request(one, instrument, params=params)
        assert preview(body) == ((25, 0, 0), [])
        run(anyone, body)
        assert n_trials(anyone, one) == 25


@pytest.mark.parametrize("kind", ["audit", "sensitivity"])
def test_the_count_is_that_of_the_click(anyone: TestClient, long_market: Engine, kind: str) -> None:
    """One that ends while the run waits was not seen when the user pressed the button."""
    one, instrument = family(anyone), item(anyone)
    done = run(anyone, request(one, instrument))["data"]["id"]
    body = request(one, instrument, params=NEIGHBOUR)
    waits = start(anyone, done, kind)
    sent = ask(anyone, "POST", "/backtests", 202, body)
    pending = {"code": "JOBS_PENDING", "args": {"jobs": 1}}
    assert sent["meta"]["warnings"] == [pending]
    finish(anyone, waits)
    finish(anyone, sent)
    assert n_trials(anyone, one) == 2
    # The next switch counts all of them.
    body = request(one, instrument, params={"fast": 16, "slow": 80})
    answer = ask(anyone, "POST", "/backtests/preview", 200, body)["data"]
    assert (answer["trials_to_add"], answer["trials_from_sensitivity"]) == (23, 22)
    run(anyone, body)
    assert n_trials(anyone, one) == 25


def test_the_count_stays_if_the_family_changes_while_it_waits(
    anyone: TestClient, long_market: Engine
) -> None:
    """The other way round: the preview said 23 more, and a job before it runs one of them."""
    one, instrument = family(anyone), item(anyone)
    done = run(anyone, request(one, instrument))["data"]["id"]
    finish(anyone, start(anyone, done, "sensitivity"))
    first = ask(anyone, "POST", "/backtests", 202, request(one, instrument, params=NEIGHBOUR))
    second = ask(
        anyone, "POST", "/backtests", 202, request(one, instrument, params={"fast": 16, "slow": 80})
    )
    assert codes(first) == ["SENSITIVITY_COUNTED"]
    assert codes(second) == ["JOBS_PENDING", "SENSITIVITY_COUNTED"]
    finish(anyone, second)
    assert n_trials(anyone, one) == 25  # each neighbour once, whoever counted it


def test_n_of_an_audit_is_that_of_its_start(anyone: TestClient, long_market: Engine) -> None:
    one, instrument = family(anyone), item(anyone)
    done = run(anyone, request(one, instrument))["data"]["id"]
    ask(anyone, "POST", "/backtests", 202, request(one, instrument, grid=GRID))
    sent = start(anyone, done)
    after = ask(
        anyone, "POST", "/backtests", 202, request(one, instrument, params={"fast": 5, "slow": 200})
    )
    assert sent["meta"]["warnings"] == [{"code": "JOBS_PENDING", "args": {"jobs": 1}}]
    finish(anyone, after)
    assert n_trials(anyone, one) == 10
    answer = ask(anyone, "GET", f"/audits/{sent['data']['job_id']}")
    assert answer["data"]["n_trials"] == 9
    args = {"n_trials": 9, "n_trials_now": 10}
    assert answer["meta"]["warnings"] == [{"code": "TRIALS_ADDED_SINCE", "args": args}]


def test_tried_in_another_family(anyone: TestClient, long_market: Engine) -> None:
    instrument = item(anyone)
    run(anyone, request(family(anyone), instrument, grid=GRID))
    one = family(anyone, external=3)
    done = run(anyone, request(one, instrument))["data"]["id"]
    # 20/100 is in both, so it is in N of this family already.
    args = {"trials": 8, "families": 1, "external_trials": 3}
    warned = [{"code": "TRIED_IN_OTHER_FAMILY", "args": args}]
    sent = start(anyone, done)
    assert sent["meta"]["warnings"] == warned
    finish(anyone, sent)
    answer = ask(anyone, "GET", f"/audits/{sent['data']['job_id']}")
    assert (answer["data"]["n_trials"], answer["meta"]["warnings"]) == (4, warned)


# --- a report that is older than the family


def test_an_old_audit(anyone: TestClient, long_market: Engine) -> None:
    one, instrument = family(anyone, external=1), item(anyone)
    done = run(anyone, request(one, instrument))["data"]["id"]
    old = audit(anyone, done)
    path = f"/audits/{old['data']['id']}"
    assert codes(old) == []
    run(anyone, request(one, instrument, grid=GRID))  # some are neighbours, so it counts 25
    ask(anyone, "PUT", f"/families/{one}/external-trials", 200, {"external_trials": 5})
    now = ask(anyone, "GET", path)
    args = {"n_trials": 2, "n_trials_now": 30}
    assert now["meta"]["warnings"] == [{"code": "TRIALS_ADDED_SINCE", "args": args}]
    assert now["data"] == old["data"]  # and the verdict stays

    move_prices(long_market, anyone)
    now = ask(anyone, "GET", path)
    assert codes(now) == ["TRIALS_ADDED_SINCE", "DATA_CHANGED"]
    assert now["data"] == old["data"]
    sent = start(anyone, done)
    assert codes(sent) == ["DATA_CHANGED"]
    finish(anyone, sent)
    new = ask(anyone, "GET", f"/audits/{sent['data']['job_id']}")
    assert (codes(new), new["data"]["n_trials"]) == ([], 30)
    assert n_trials(anyone, one) == 30
    items = ask(anyone, "GET", f"/audits?backtest_id={done}&limit=1")["data"]
    assert [one["id"] for one in items["items"]] == [new["data"]["id"]]
    items = ask(anyone, "GET", f"/audits?backtest_id={done}&cursor={items['next_cursor']}")["data"]
    assert [one["id"] for one in items["items"]] == [old["data"]["id"]]


def test_the_data_of_another_instrument_of_the_family(
    owner: TestClient, long_market: Engine
) -> None:
    """The report is about the data of the whole family."""
    one = family(owner)
    done = run(owner, request(one, number(owner, "ZQLONG")))["data"]["id"]
    run(owner, request(one, number(owner, "ZQBIT")))
    found = audit(owner, done)
    assert (codes(found), found["data"]["n_trials"]) == ([], 2)
    change(
        long_market,
        "UPDATE prices_daily SET adj_close = adj_close * 0.99 WHERE instrument_id = :id",
        id=number(owner, "ZQBIT"),
    )
    assert codes(ask(owner, "GET", f"/audits/{found['data']['id']}")) == ["DATA_CHANGED"]
    assert codes(ask(owner, "GET", f"/backtests/{done}")) == []


# --- where it is kept


def test_what_an_audit_of_the_owner_writes(owner: TestClient, long_market: Engine) -> None:
    done = run(owner, request(family(owner), item(owner), grid=GRID))["data"]
    before = sizes(long_market)
    audit(owner, done["id"])
    grown = {name: n - before[name] for name, n in sizes(long_market).items() if n != before[name]}
    assert grown == {"jobs": 1, "audit_reports": 1}  # the rows of the run were still good
    move_prices(long_market, owner)
    found = audit(owner, done["id"])["data"]
    with long_market.connect() as connection:
        rows = connection.execute(
            text("SELECT id::text, count(*) OVER () AS n FROM audit_reports ORDER BY created_at")
        ).all()
        of_run, trials = connection.execute(
            text("SELECT count(DISTINCT run_id), count(*) FROM trials")
        ).one()
        kept = connection.execute(text("SELECT count(*) FROM jobs WHERE result IS NOT NULL"))
        assert kept.scalar_one() == 0
    assert (rows[-1].id, rows[-1].n) == (found["id"], 2)
    assert (of_run, trials) == (1, 18)  # nine new rows, and N is the same
    assert (found["n_trials"], n_trials(owner, done["family_id"])) == (9, 9)


def test_the_demo_writes_only_jobs(visitor: TestClient, long_market: Engine) -> None:
    before = sizes(long_market)
    done = run(visitor, request(family(visitor), item(visitor)))["data"]["id"]
    for kind in (*CHECKS, "audit"):
        finish(visitor, start(visitor, done, kind))
    after = sizes(long_market)
    assert {name for name in after if after[name] != before[name]} == {"jobs"}
    assert after["jobs"] == before["jobs"] + 5
    assert {name: after[name] for name in OF_OWNER} == dict.fromkeys(OF_OWNER, 0)
    assert not hasattr(DemoWriter, "hide")


def test_a_dividend_gap_is_not_stored(owner: TestClient, long_market: Engine) -> None:
    """`qts purge` keeps the reports and the requests, and the days of a gap are of the source."""
    done = run(owner, request(family(owner), item(owner)))["data"]
    gap = (done["start"], done["end"])
    change(
        long_market,
        "INSERT INTO data_gaps (instrument_id, kind, gap_start, gap_end, missing_count, source) "
        "VALUES (:id, 'dividend', :start, :end, 3, 'alpaca')",
        id=done["instrument_id"],
        start=gap[0],
        end=gap[0],
    )
    expected = {
        "code": "DIVIDEND_GAP",
        "args": {"symbol": "ZQLONG", "start": gap[0], "end": gap[0], "missing": 3},
    }
    sent = start(owner, done["id"])
    assert sent["meta"]["warnings"] == [expected]
    finish(owner, sent)
    found = ask(owner, "GET", f"/audits/{sent['data']['job_id']}")
    assert expected in found["data"]["warnings"] and expected not in found["meta"]["warnings"]
    with long_market.connect() as connection:
        for table in ("audit_reports", "jobs"):
            stored = connection.execute(text(f"SELECT t::text FROM {table} t")).scalars()
            assert "DIVIDEND_GAP" not in "".join(stored)


def test_purged_and_never_run_and_not_there(owner: TestClient, long_market: Engine) -> None:
    done, other = (run(owner, request(family(owner), item(owner)))["data"]["id"] for _ in range(2))
    for kind in CHECKS:
        finish(owner, start(owner, done, kind))
    report = audit(owner, done)["data"]
    for table in ("jobs", "backtest_runs"):
        change(long_market, f"UPDATE {table} SET {EMPTIED[table][2]}")
    change(long_market, "DELETE FROM prices_daily WHERE source = 'alpaca'")
    for kind in CHECKS:
        found = ask(owner, "GET", f"/backtests/{done}/{kind}")["data"]
        assert found["result"] is None and found["run_id"] == done
        assert found["notes"] == {"result": {"empty": "PURGED", "warnings": []}}
        never = error(owner, "GET", f"/backtests/{other}/{kind}", 404)
        assert never == ("NOT_FOUND", {"reason": "never_run"})
        missing = f"/backtests/00000000-0000-4000-8000-000000000009/{kind}"
        assert error(owner, "GET", missing, 404) == ("NOT_FOUND", {})
    # The report has only summaries, so it stays. Its neighbours still count.
    kept = ask(owner, "GET", f"/audits/{report['id']}")
    assert kept["data"] == report
    assert codes(kept) == ["DATA_NOT_COMPARED"]


# --- who may, and when not


def test_another_visitor(visitor: TestClient, mixed_database: Engine) -> None:
    done = run(visitor, request(family(visitor), item(visitor)))["data"]["id"]
    for kind in CHECKS:
        finish(visitor, start(visitor, done, kind))
    report = audit(visitor, done)["data"]["id"]
    waits = start(visitor, done)["data"]["job_id"]
    visitor.headers["X-Demo-Session"] = OTHER
    for method, path in (
        *(("POST", f"/backtests/{done}/{kind}") for kind in (*CHECKS, "audit")),
        *(("GET", f"/backtests/{done}/{kind}") for kind in CHECKS),
        ("GET", f"/audits?backtest_id={done}"),
        ("GET", f"/audits/{report}"),
        ("GET", f"/jobs/{waits}"),
        ("DELETE", f"/jobs/{waits}"),
    ):
        assert error(visitor, method, path, 404) == ("NOT_FOUND", {}), path
    del visitor.headers["X-Demo-Session"]
    needed = ("BAD_REQUEST", {"header": "X-Demo-Session", "expected": "uuid"})
    for kind in (*CHECKS, "audit"):
        assert error(visitor, "POST", f"/backtests/{done}/{kind}", 400) == needed


def test_a_shared_example(visitor: TestClient, mixed_database: Engine) -> None:
    done = run(visitor, request(family(visitor), item(visitor)))["data"]["id"]
    finish(visitor, start(visitor, done, "sensitivity"))
    report = audit(visitor, done)
    change(mixed_database, "UPDATE jobs SET session_id = NULL, expires_at = NULL")
    visitor.headers["X-Demo-Session"] = OTHER
    found = ask(visitor, "GET", f"/audits/{report['data']['id']}")
    assert (found["data"], codes(found)) == (report["data"], [])
    assert ask(visitor, "GET", f"/backtests/{done}/sensitivity")["data"]["result"]


def test_a_hidden_family(owner: TestClient, long_market: Engine) -> None:
    one = family(owner)
    done = run(owner, request(one, item(owner)))["data"]["id"]
    report = audit(owner, done)["data"]
    ask(owner, "POST", f"/families/{one}/hide")
    for kind in (*CHECKS, "audit"):
        refused = error(owner, "POST", f"/backtests/{done}/{kind}", 409)
        assert refused == ("CONFLICT", {"reason": "family_is_hidden"})
    assert ask(owner, "GET", f"/audits/{report['id']}")["data"] == report


def test_prices_that_are_gone(owner: TestClient, long_market: Engine) -> None:
    """An audit needs every instrument of the family. The checks need only their own."""
    one = family(owner)
    done = run(owner, request(one, number(owner, "ZQLONG")))["data"]["id"]
    run(owner, request(one, number(owner, "ZQBIT")))
    waits = start(owner, done)
    remove = (
        "DELETE FROM prices_daily WHERE instrument_id = "
        "(SELECT id FROM instruments WHERE symbol = :symbol)"
    )
    change(long_market, remove, symbol="ZQBIT")
    assert finish(owner, waits, "failed")["error_code"] == "INSUFFICIENT_DATA"
    missing = ("INSUFFICIENT_DATA", {"symbols": ["ZQBIT"]})
    assert error(owner, "POST", f"/backtests/{done}/audit", 422) == missing
    waiting = [start(owner, done, kind) for kind in CHECKS]
    finish(owner, waiting[0])
    finish(owner, waiting[1])
    waiting = [start(owner, done, kind) for kind in CHECKS]
    change(long_market, remove, symbol="ZQLONG")
    for sent in waiting:
        assert finish(owner, sent, "failed")["error_code"] == "INSUFFICIENT_DATA"
    for kind in CHECKS:
        refused = error(owner, "POST", f"/backtests/{done}/{kind}", 422)
        assert refused == ("INSUFFICIENT_DATA", {"symbols": ["ZQLONG"]})
    assert sizes(long_market)["audit_reports"] == 0


def test_a_part_of_the_prices_is_not_enough(owner: TestClient, long_market: Engine) -> None:
    """The first day is gone, so the same config would be about fewer days than its name says."""
    done = run(owner, request(family(owner), item(owner)))["data"]
    waits = ask(owner, "POST", "/backtests", 202, request(done["family_id"], item(owner)))
    change(long_market, "DELETE FROM prices_daily WHERE date <= :day", day=done["start"])
    assert finish(owner, waits, "failed")["error_code"] == "INSUFFICIENT_DATA"
    refused = error(owner, "POST", f"/backtests/{done['id']}/audit", 422)
    assert refused == ("INSUFFICIENT_DATA", {"symbols": ["ZQLONG"]})


@pytest.mark.parametrize(
    ("body", "field"),
    [
        ({"paths": 999}, "body.paths"),
        ({"paths": True}, "body.paths"),
        ({"paths": 1000.5}, "body.paths"),
        ({"seed": -1}, "body.seed"),
        ({"rounds": 1000}, "body.rounds"),
    ],
)
def test_a_wrong_audit(
    visitor: TestClient, mixed_database: Engine, body: dict[str, Any], field: str
) -> None:
    run_id = "00000000-0000-4000-8000-000000000009"
    code, details = error(visitor, "POST", f"/backtests/{run_id}/audit", 422, body)
    assert (code, details["fields"][0]["field"]) == ("VALIDATION", field)
    for kind in CHECKS:
        assert error(visitor, "POST", f"/backtests/{run_id}/{kind}", 422, {"seed": 1})


def test_the_limits_of_hosted(
    owner: TestClient, long_market: Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    done = run(owner, request(family(owner), item(owner)))["data"]
    long = run(owner, request(family(owner), item(owner), start="2000-01-01", end=done["end"]))[
        "data"
    ]
    path = f"/backtests/{done['id']}/audit"
    limit, command = "LIMIT_EXCEEDED", "uv run --env-file .env qts audit run"
    for mode, most in (("local", 10_000), ("hosted", 2000)):
        monkeypatch.setenv("RUN_MODE", mode)
        more = f"{command} {done['id']} --seed 42 --paths {most + 1}"
        found = error(owner, "POST", path, 422, {"paths": most + 1})
        assert found == (limit, {"max_paths": most, "command": more})
    days = long["metrics"]["n_obs"] + 1
    assert days > 1260
    for kind in (*CHECKS, "audit"):
        refused = error(owner, "POST", f"/backtests/{long['id']}/{kind}", 422)
        assert refused[1].pop("command").startswith(f"{command} {long['id']}")
        assert refused == (limit, {"days": days, "max_days": 1260})
    size = audit(owner, done["id"], {})["data"]["config"]
    assert (size["rounds"], size["pbo_blocks"], size["g2_cuts"]) == (2000, 10, "sample")


# --- a cancel stops it, in every step

# What the audit of the core calls for each gate. A new gate, or a step with another name, must be
# added here. Look-ahead reads no market, so a cancel in it ends the audit right after it.
STEPS = {
    "G1_DATA": "evaluate",
    "G2_LOOK_AHEAD": "look_ahead",
    "G3_DSR": "family_deflated_sharpe",
    "G4_PBO": "group_overfitting",
    "G5_PERMUTATION": "permutation",
    "G6_WALK_FORWARD": "walk_forward",
    "G7_COST_STRESS": "cost_stress",
    "G8_SENSITIVITY": "sensitivity",
    "the hash of the data": "current_trials",
}
WITHOUT_MARKET = "look_ahead"


def watched_steps(
    monkeypatch: pytest.MonkeyPatch, at_start: Callable[[str], None] = lambda _: None
) -> tuple[list[str], list[str]]:
    """The names of the steps that started, and of those that came to their end."""
    started: list[str] = []
    ended: list[str] = []

    def watch(name: str) -> None:
        real = getattr(core, name)

        def step(*arguments: Any, **named: Any) -> Any:
            started.append(name)
            at_start(name)
            result = real(*arguments, **named)
            ended.append(name)
            return result

        monkeypatch.setattr(core, name, step)

    for name in STEPS.values():
        watch(name)
    return started, ended


def test_every_step_of_an_audit_reads_the_market(
    long_market: Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    """This is the only way to stop an audit. If the core ever reads the prices once and keeps
    them, a cancel would wait for the whole audit, so this has to fail then."""
    assert set(STEPS) - {"the hash of the data"} == set(GATES)
    with long_market.connect() as connection:
        found = connection.execute(text("SELECT id FROM instruments WHERE symbol = 'DM01'"))
        market = read_market(connection, found.scalar_one())
    days = market.prices.index
    first, last = days[-1260].date(), days[-1].date()
    base = Config(
        "sma_cross", {"fast": 20, "slow": 100}, (market.instrument_id,), first, last, US_COSTS, 0.02
    )
    configs = [base, *neighbours(base).configs[:11]]
    ledger = MemoryLedger()
    record_trials(ledger, configs, market)

    now = [""]
    reads: dict[str, int] = {}

    def look() -> None:
        reads[now[0]] = reads.get(now[0], 0) + 1

    started, ended = watched_steps(monkeypatch, lambda name: now.__setitem__(0, name))
    markets = {market.instrument_id: WatchedMarket.of(market, look)}
    core.audit(base, ledger, markets, rounds=1000)
    assert set(started) == set(STEPS.values()) and started == ended
    assert set(STEPS.values()) - reads.keys() == {WITHOUT_MARKET}
    # Not only at the start of a step: again for each config, or for each neighbour. The random
    # rounds of the permutation are one calculation for all configs.
    for name in ("family_deflated_sharpe", "group_overfitting", "walk_forward"):
        assert reads[name] >= len(configs), (name, reads)
    assert reads["sensitivity"] >= 24
    assert reads["current_trials"] >= len(configs)


@pytest.mark.parametrize("step", list(STEPS.values()))
def test_a_cancel_in_every_step(
    owner: TestClient, long_market: Engine, monkeypatch: pytest.MonkeyPatch, step: str
) -> None:
    done = run(owner, request(family(owner), item(owner), grid={"fast": [18, 20]}))["data"]["id"]
    move_prices(long_market, owner)  # so the audit has new trials to write
    before = sizes(long_market)
    job = start(owner, done)["data"]["job_id"]

    def cancel(name: str) -> None:
        if name == step:
            ask(owner, "DELETE", f"/jobs/{job}")

    started, ended = watched_steps(monkeypatch, cancel)
    drain(owner)
    assert ask(owner, "GET", f"/jobs/{job}")["data"]["status"] == "cancelled"
    if step == WITHOUT_MARKET:
        assert ended[-1] == step and len(started) <= len(ended) + 1
    else:
        assert (started[-1], step in ended) == (step, False)
    assert sizes(long_market) == before | {"jobs": before["jobs"] + 1}
    assert error(owner, "GET", f"/audits/{job}", 404)


@pytest.mark.parametrize("kind", CHECKS)
def test_a_cancel_in_a_check(
    anyone: TestClient, long_market: Engine, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    done = run(anyone, request(family(anyone), item(anyone), grid=GRID))["data"]["id"]
    job = start(anyone, done, kind)["data"]["job_id"]
    reads = [0]
    real = inputs.by_time

    def by_time(tick: Callable[[float], None], seconds: float) -> Callable[[], None]:
        look = real(tick, seconds)

        def third() -> None:
            reads[0] += 1
            if reads[0] == 3:
                ask(anyone, "DELETE", f"/jobs/{job}")
            look()

        return third

    monkeypatch.setattr("app.services.checks.by_time", by_time)
    drain(anyone)
    assert ask(anyone, "GET", f"/jobs/{job}")["data"]["status"] == "cancelled"
    assert reads[0] == 3
    assert error(anyone, "GET", f"/backtests/{done}/{kind}", 404)[1] == {"reason": "never_run"}


def test_the_progress_of_an_audit(
    visitor: TestClient, mixed_database: Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[float] = []
    real = queue.report

    def report(engine: Engine, job_id: Any, progress: float) -> bool:
        seen.append(progress)
        return real(engine, job_id, progress)

    done = run(visitor, request(family(visitor), item(visitor)))["data"]["id"]
    monkeypatch.setattr("app.worker.REPORT_SECONDS", 0)
    monkeypatch.setattr(queue, "report", report)
    audit(visitor, done)
    assert seen == sorted(seen) and 0 <= seen[0] < 0.2 and seen[-1] == 1
    assert all(share <= 0.95 for share in seen[:-1])


def test_the_message_of_the_warnings() -> None:
    """The texts of the two warnings that ask the user for something."""
    folder = Path(__file__).parents[2] / "web/messages"
    for language in ("th", "en"):
        texts = json.loads((folder / f"{language}.json").read_text("utf-8"))["runs"]["warnings"]
        for name in ("trials", "families", "external_trials"):
            assert f"{{{name}, number}}" in texts["TRIED_IN_OTHER_FAMILY"]
        for name in ("n_trials", "n_trials_now"):
            assert f"{{{name}, number}}" in texts["TRIALS_ADDED_SINCE"]

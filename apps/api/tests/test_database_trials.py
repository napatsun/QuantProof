"""Trials in the database (spec 04, section 5; 12, section 5). The rules are those of the core."""

import json
from collections.abc import Iterator
from dataclasses import replace
from typing import Any
from uuid import UUID, uuid4

import numpy as np
import pandas as pd
import pytest
from app.db.market import read_market
from app.db.trials import DatabaseLedger, config_from_json
from app.db.write import InvalidValueError
from quanttouchstone import provenance
from quanttouchstone.audit.report import audit
from quanttouchstone.backtest import US_COSTS, Costs
from quanttouchstone.backtest.configs import Config, neighbours
from quanttouchstone.backtest.trials import (
    MemoryLedger,
    Trial,
    TrialLedger,
    current_trials,
    n_trials,
    plan_trials,
    record_trials,
)
from quanttouchstone.backtest.validation import Market, evaluate, window_hash
from sqlalchemy import Connection, Engine, text


@pytest.fixture
def connection(demo_database: Engine) -> Iterator[Connection]:
    with demo_database.connect() as connection:
        yield connection


@pytest.fixture
def market(connection: Connection) -> Market:
    return market_of(connection, "DM01")


def market_of(connection: Connection, symbol: str) -> Market:
    query = text("SELECT id FROM instruments WHERE symbol = :symbol")
    return read_market(connection, connection.execute(query, {"symbol": symbol}).scalar_one())


def config(market: Market, strategy: str = "sma_cross", **changes: Any) -> Config:
    values: dict[str, Any] = {
        "params": {"fast": 20, "slow": 100},
        "instrument_ids": (market.instrument_id,),
        "start": market.prices.index[-300],
        "end": market.prices.index[-1],
        "costs": US_COSTS,
        "rf": 0.02,
    }
    return Config(strategy, **(values | changes))


def new_family(connection: Connection, external_trials: int = 0) -> UUID:
    family: UUID = connection.execute(
        text(
            "INSERT INTO strategy_families (name, hypothesis, external_trials) "
            "VALUES ('f', 'h', :external) RETURNING id"
        ),
        {"external": external_trials},
    ).scalar_one()
    return family


def new_run(connection: Connection, family: UUID, config: Config, market: Market) -> UUID:
    content = json.loads(config.json)
    rest = {name: content[name] for name in ("start", "end", "costs", "rf")}
    run: UUID = connection.execute(
        text(
            "INSERT INTO backtest_runs (family_id, strategy, instrument_ids, params, config, seed, "
            "code_version, data_hash, metrics) VALUES (:family, :strategy, :ids, "
            "CAST(:params AS jsonb), CAST(:config AS jsonb), :seed, 'c', :data, '{}') RETURNING id"
        ),
        {
            "family": family,
            "strategy": config.strategy,
            "ids": list(config.instrument_ids),
            "params": json.dumps(content["params"]),
            "config": json.dumps(rest),
            "seed": 42 if config.seed is None else config.seed,
            "data": window_hash(config, market),
        },
    ).scalar_one()
    return run


def ledger_for(connection: Connection, config: Config, market: Market, **family: int) -> Any:
    family_id = new_family(connection, **family)
    return DatabaseLedger(connection, family_id, new_run(connection, family_id, config, market))


def rows(connection: Connection) -> int:
    count: int = connection.execute(text("SELECT count(*) FROM trials")).scalar_one()
    return count


def changed(connection: Connection, market: Market) -> Market:
    """After a new dividend: every earlier adjusted price is a little lower."""
    connection.execute(
        text(
            "UPDATE prices_daily SET adj_close = adj_close * 0.99 "
            "WHERE instrument_id = :id AND date < '2026-12-01'"
        ),
        {"id": market.instrument_id},
    )
    return read_market(connection, market.instrument_id)


def test_data_a_b_a(connection: Connection, market: Market) -> None:
    base = config(market)
    ledger = ledger_for(connection, base, market)
    record_trials(ledger, [base], market)
    (first,) = current_trials(ledger, {market.instrument_id: market})

    savepoint = connection.begin_nested()
    other = changed(connection, market)
    savepoint.rollback()  # the prices are A again, `other` keeps B
    record_trials(ledger, [base], other)
    (second,) = current_trials(ledger, {market.instrument_id: other})
    assert second.data_hash != first.data_hash
    assert second.sharpe_per_period != first.sharpe_per_period
    assert (rows(connection), n_trials(ledger)) == (2, 1)

    again = read_market(connection, market.instrument_id)
    record_trials(ledger, [base], again)
    assert current_trials(ledger, {market.instrument_id: again}) == (first,)
    assert (rows(connection), n_trials(ledger)) == (2, 1)


def test_code_a_b_a(
    connection: Connection, market: Market, monkeypatch: pytest.MonkeyPatch
) -> None:
    base = config(market)
    markets = {market.instrument_id: market}
    ledger = ledger_for(connection, base, market)
    record_trials(ledger, [base], market)
    (first,) = current_trials(ledger, markets)
    second = replace(first, code_version="other", sharpe_per_period=9.0)
    ledger.add([second])
    with monkeypatch.context() as other:
        other.setattr(provenance, "CODE_VERSION", "other")
        assert current_trials(ledger, markets) == (second,)
    assert current_trials(ledger, markets) == (first,)
    assert (rows(connection), n_trials(ledger)) == (2, 1)


def test_whole_family_can_be_computed_again(connection: Connection) -> None:
    """From `trials.config` and the prices in the database, and nothing else."""
    symbols = ("DM01", "DM40", "DMCOIN")
    markets = {m.instrument_id: m for m in (market_of(connection, name) for name in symbols)}
    first, second, coin = markets.values()
    connection.execute(
        text(
            "INSERT INTO rates_daily SELECT 'UST13W', date, -0.001 + 0.00001 * row_number() OVER "
            "(ORDER BY date), 'synthetic' FROM prices_daily WHERE instrument_id = :id"
        ),
        {"id": first.instrument_id},
    )
    first = markets[first.instrument_id] = read_market(connection, first.instrument_id)
    odd_costs = Costs(0.0000012345, 12.3456789012)
    family = [
        config(first),
        config(first, params={"fast": 5, "slow": 50}, rf="UST13W"),
        config(first, "bollinger", params={"n": 20, "k": 2}, rf=-0.005, costs=odd_costs),
        config(first, "random", params={"hold": 10}, seed=2**40 + 1),
        config(second, "donchian", params={"n": 55, "m": 20}, rf=0),
        config(second, "buy_hold", params={}),
        config(coin, "macd", params={"fast": 12, "slow": 26, "signal": 9}),
    ]
    ledger = ledger_for(connection, family[0], first)
    before = {}
    for item in family:
        (instrument_id,) = item.instrument_ids
        record_trials(ledger, [item], markets[instrument_id])
        before[item.config_hash] = evaluate(item, markets[instrument_id])
    connection.commit()

    query = text("SELECT config, config_hash, sharpe_per_period, n_obs FROM trials ORDER BY id")
    stored = connection.execute(query).all()
    assert len(stored) == len(family)
    for row in stored:
        again = config_from_json(row.config)
        assert again.config_hash == row.config_hash
        (instrument_id,) = again.instrument_ids
        result = evaluate(again, read_market(connection, instrument_id))
        old = before[row.config_hash]
        np.testing.assert_array_equal(result.backtest.returns, old.backtest.returns)
        assert result.n_obs == row.n_obs
        assert result.sharpe_per_period == pytest.approx(row.sharpe_per_period, rel=1e-9)
    assert ledger.configs() == tuple(family)


def test_n_counts_configs_and_external_trials(connection: Connection, market: Market) -> None:
    base = config(market)
    ledger = ledger_for(connection, base, market, external_trials=5)
    record_trials(ledger, [base, config(market, params={"fast": 10, "slow": 50})], market)
    record_trials(ledger, [base], market)
    assert (rows(connection), n_trials(ledger)) == (2, 7)


def test_families_are_separate(connection: Connection, market: Market) -> None:
    base = config(market)
    one, two = (ledger_for(connection, base, market) for _ in range(2))
    record_trials(one, [base], market)
    assert two.configs() == ()
    record_trials(two, [base], market)
    assert (n_trials(one), n_trials(two), rows(connection)) == (1, 1, 2)


def test_a_failed_row_adds_none(connection: Connection, market: Market) -> None:
    base = config(market)
    ledger = ledger_for(connection, base, market)
    good = Trial(base, "d", "c", None, 10)
    with pytest.raises(InvalidValueError, match=r"trials.sharpe_per_period"):
        ledger.add([good, replace(good, data_hash="e", sharpe_per_period=float("nan"))])
    assert rows(connection) == 0
    ledger.add([good])  # the transaction still works
    ledger.add([])
    assert ledger.find(base.config_hash, "d", "c") == good
    assert ledger.find(base.config_hash, "e", "c") is None


@pytest.mark.parametrize("rf", ["UST13W", 0.02, 0, -0.005])
@pytest.mark.parametrize(
    ("strategy", "params", "seed"),
    [
        ("sma_cross", {"fast": 20, "slow": 100}, None),
        ("bollinger", {"n": 20, "k": 2}, None),
        ("random", {"hold": 10}, 2**40 + 1),
    ],
)
def test_run_gives_back_the_config_of_its_trial(
    connection: Connection,
    market: Market,
    strategy: str,
    params: dict[str, Any],
    seed: int | None,
    rf: float | str,
) -> None:
    """`backtest_runs.config` and the other columns of the run (spec 04, section 5)."""
    rates = pd.Series(0.04, index=market.prices.index)
    market = replace(market, rates=rates)
    base = config(market, strategy, params=params, seed=seed, rf=rf)
    ledger = ledger_for(connection, base, market)
    record_trials(ledger, [base], market)
    run = connection.execute(text("SELECT id, config, seed FROM backtest_runs")).one()
    assert set(run.config) == {"start", "end", "costs", "rf"}
    assert run.seed == (42 if seed is None else seed)

    connection.execute(
        text(
            "INSERT INTO jobs (kind, scope, status, request) VALUES ('sensitivity', 'owner', "
            "'succeeded', jsonb_build_object('run_id', CAST(:run AS text)))"
        ),
        {"run": run.id},
    )
    (found,) = ledger.examined()
    stored = connection.execute(
        text("SELECT config_hash FROM trials WHERE run_id = :run"), {"run": run.id}
    ).scalar_one()
    assert found == base
    assert found.config_hash == stored


@pytest.mark.parametrize("kind", ["sensitivity", "audit"])
def test_neighbours_count_like_in_memory(connection: Connection, market: Market, kind: str) -> None:
    base = config(market)
    memory = MemoryLedger()
    record_trials(memory, [base], market)
    ledger = ledger_for(connection, base, market)
    record_trials(ledger, [base], market)
    switch = [neighbours(base).configs[0]]
    run = connection.execute(text("SELECT id FROM backtest_runs")).scalar_one()

    def mark(status: str = "succeeded", scope: str = "owner") -> None:
        if kind == "audit":
            connection.execute(
                text(
                    "INSERT INTO audit_reports (run_id, verdict, gates, config, n_trials, seed, "
                    "code_version, data_hash) VALUES (:run, 'INVALID', '[]', '{}', 1, 42, '', '')"
                ),
                {"run": run},
            )
            return
        connection.execute(
            text(
                "INSERT INTO jobs (kind, scope, status, request) VALUES ('sensitivity', :scope, "
                ":status, jsonb_build_object('run_id', CAST(:run AS text)))"
            ),
            {"run": run, "status": status, "scope": scope},
        )

    if kind == "sensitivity":
        mark(status="failed")
        mark(scope="demo")
    assert ledger.examined() == ()
    assert plan_trials(ledger, switch).to_add == 1

    mark()
    mark()  # a second time changes nothing
    memory.mark_examined(base)
    assert ledger.examined() == (base,)
    assert plan_trials(ledger, switch) == plan_trials(memory, switch)
    assert record_trials(ledger, switch, market) == record_trials(memory, switch, market)
    assert ledger.configs() == memory.configs()


def test_audit_reads_from_the_database_like_from_memory(
    connection: Connection, market: Market
) -> None:
    base = config(market)
    family = [base, config(market, params={"fast": 10, "slow": 50})]
    memory: TrialLedger = MemoryLedger()
    ledger = ledger_for(connection, base, market)
    reports = []
    for each in (memory, ledger):
        record_trials(each, family, market)
        markets = {market.instrument_id: market}
        reports.append(audit(base, each, markets, rounds=100, blocks=10, cuts="sample"))
    assert reports[0] == reports[1]


def test_wrong_use(connection: Connection, market: Market) -> None:
    base = config(market)
    with pytest.raises(LookupError, match="no family"):
        DatabaseLedger(connection, uuid4())
    with pytest.raises(LookupError, match="no instrument"):
        read_market(connection, 0)
    with pytest.raises(ValueError, match="run_id is required"):
        DatabaseLedger(connection, new_family(connection)).add([Trial(base, "d", "c", None, 1)])

    ledger = ledger_for(connection, base, market)
    connection.execute(
        text(
            "INSERT INTO trials (family_id, run_id, config, config_hash, data_hash, code_version, "
            "n_obs) SELECT family_id, id, CAST(:config AS jsonb), 'wrong', 'd', 'c', 1 "
            "FROM backtest_runs"
        ),
        {"config": base.json},
    )
    with pytest.raises(RuntimeError, match="no longer has its config_hash"):
        ledger.configs()

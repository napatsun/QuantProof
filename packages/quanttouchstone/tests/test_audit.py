"""The whole audit and its report (spec 04, section 5; 05, section 6; 07, sections 9 and 11)."""

import json
from dataclasses import replace
from datetime import date, timedelta
from hashlib import sha256
from typing import Any

import numpy as np
import pandas as pd
import pytest
from quanttouchstone import provenance
from quanttouchstone.audit.deflated_sharpe import family_deflated_sharpe, probabilistic_sharpe
from quanttouchstone.audit.gates import GATES, THRESHOLDS
from quanttouchstone.audit.overfitting import group_overfitting
from quanttouchstone.audit.report import WARNINGS, DividendGap, Report, audit, audit_best
from quanttouchstone.backtest import US_COSTS
from quanttouchstone.backtest.configs import Config, parameter_grid
from quanttouchstone.backtest.strategies import STRATEGIES
from quanttouchstone.backtest.trials import MemoryLedger, n_trials, record_trials
from quanttouchstone.backtest.validation import Market, sensitivity, walk_forward, window_hash
from quanttouchstone.montecarlo.permutation import permutation
from quanttouchstone.montecarlo.stress import cost_stress
from quanttouchstone.synthetic import build_demo_data

FAST: dict[str, Any] = {"rounds": 200, "blocks": 10}


@pytest.fixture(scope="module")
def demo() -> Market:
    prices = build_demo_data().prices_daily
    prices = prices[prices["symbol"] == "DM01"].set_index("date")
    prices.index = pd.DatetimeIndex(prices.index)
    return Market(1, "DM01", "USD", 252, prices)


@pytest.fixture(scope="module")
def group(demo: Market) -> list[Config]:
    """12 configs of the last 1,000 days."""
    grid = parameter_grid(
        "sma_cross", {"fast": 10, "slow": 50}, {"fast": [10, 20, 30], "slow": [50, 80, 100, 150]}
    )
    return [config(demo, params=params) for params in grid.params]


def config(market: Market, days: int = 1_000, **changes: Any) -> Config:
    values: dict[str, Any] = {
        "strategy": "sma_cross",
        "params": {"fast": 10, "slow": 50},
        "instrument_ids": (market.instrument_id,),
        "start": market.prices.index[-days],
        "end": market.prices.index[-1],
        "costs": US_COSTS,
        "rf": 0.02,
        "seed": 3,
    }
    return Config(**(values | changes))


def filled(market: Market, configs: list[Config], external: int = 0) -> MemoryLedger:
    ledger = MemoryLedger(external)
    record_trials(ledger, configs, market)
    return ledger


def by_id(report: Report) -> dict[str, Any]:
    return {gate.id: gate for gate in report.gates}


def codes(report: Report) -> list[str]:
    return [warning.code for warning in report.warnings]


def trending(seed: int = 1, days: int = 1_100) -> Market:
    """Up and down in turn for 60 days each, which a fast average can follow."""
    random = np.random.default_rng(seed)
    drift = np.where(np.arange(days) // 60 % 2 == 0, 0.003, -0.003)
    close = 100 * np.exp(np.cumsum(drift + random.normal(0, 0.01, days)))
    opened = close * np.exp(random.normal(0, 0.002, days))
    prices = pd.DataFrame(
        {
            "open": opened,
            "high": np.maximum(opened, close),
            "low": np.minimum(opened, close),
            "close": close,
            "adj_close": close,
        },
        index=pd.bdate_range("2018-01-01", periods=days),
    )
    return Market(1, "TREND", "USD", 252, prices)


def test_the_gates_use_the_existing_functions(demo: Market, group: list[Config]) -> None:
    ledger = filled(demo, group)
    chosen = group[4]
    report = audit(chosen, ledger, {1: demo}, seed=5, **FAST)
    gates = by_id(report)
    assert tuple(gates) == GATES
    forward = walk_forward(group, demo)
    expected = {
        "G2_LOOK_AHEAD": 0,
        "G3_DSR": family_deflated_sharpe(chosen, ledger, {1: demo}).dsr,
        "G4_PBO": group_overfitting(chosen, group, demo, blocks=10).pbo,
        "G5_PERMUTATION": permutation(chosen, group, demo, seed=5, rounds=200).p_value,
        "G6_WALK_FORWARD": forward.efficiency,
        "G7_COST_STRESS": cost_stress(chosen, demo, seed=9, rounds=7).double_cost_return,
        "G8_SENSITIVITY": sensitivity(chosen, demo).positive_share,
    }
    assert {name: gates[name].value for name in expected} == expected


def test_report(demo: Market, group: list[Config]) -> None:
    ledger = filled(demo, group)
    report = audit(group[0], ledger, {1: demo}, seed=5, rounds=200, blocks=10, cuts="sample")
    assert report.n_trials == 12
    assert (report.seed, report.code_version) == (5, provenance.CODE_VERSION)
    checked = report.config.pop("g2_days_checked")
    assert 20 < checked <= 40
    assert report.config == {
        "thresholds": dict(THRESHOLDS),
        "rounds": 200,
        "permutation_rounds": 200,
        "pbo_blocks": 10,
        "g2_cuts": "sample",
        "g2_days_total": 999,
    }
    lines = sorted(f"{member.config_hash}:{window_hash(member, demo)}" for member in group)
    assert report.data_hash == sha256("\n".join(lines).encode()).hexdigest()

    content = json.loads(json.dumps(report.as_dict(), allow_nan=False))
    assert set(content["gates"][2]) == {
        "id",
        "status",
        "affects_verdict",
        "value",
        "threshold",
        "reason_key",
        "reason_args",
    }
    for gate in content["gates"]:
        assert (gate["status"] == "pass") == (gate["reason_key"] is None)
        assert gate["affects_verdict"] == (gate["id"] != "G4_PBO")
    for warning in content["warnings"]:
        assert set(warning) == {"code", "args"}
        assert set(warning["args"]) == WARNINGS[warning["code"]]


def test_family_hash() -> None:
    pairs = [("a" * 64, "b" * 64), ("c" * 64, "d" * 64)]
    expected = "ba601b7806b324f9210395cbd1639f28b6eca4b15bb154f4c540d95f66e639f3"
    assert provenance.family_hash(pairs) == expected
    assert provenance.family_hash(reversed(pairs)) == expected


def test_defaults_are_those_of_local(demo: Market, group: list[Config]) -> None:
    report = audit(group[0], filled(demo, group), {1: demo})
    settings = {name: report.config[name] for name in ("rounds", "pbo_blocks", "g2_cuts")}
    assert settings == {"rounds": 10_000, "pbo_blocks": 16, "g2_cuts": "all"}
    assert report.config["g2_days_checked"] == report.config["g2_days_total"] == 999
    # There are fewer shifts than rounds, so each is used once.
    assert report.config["permutation_rounds"] < 10_000
    assert report.seed == 42


def test_the_same_seed_gives_the_same_report_and_no_new_trials(
    demo: Market, group: list[Config]
) -> None:
    ledger = filled(demo, group, external=3)
    rows = ledger.rows
    first = audit(group[0], ledger, {1: demo}, seed=5, **FAST)
    assert audit(group[0], ledger, {1: demo}, seed=5, **FAST) == first
    assert (ledger.rows, n_trials(ledger)) == (rows, 15)
    other = audit(group[0], ledger, {1: demo}, seed=6, **FAST)
    assert by_id(other)["G5_PERMUTATION"] != by_id(first)["G5_PERMUTATION"]


def test_the_required_sharpe_ratio_gives_a_dsr_of_95_percent(
    demo: Market, group: list[Config]
) -> None:
    ledger = filled(demo, group)
    gate = by_id(audit(group[0], ledger, {1: demo}, **FAST))["G3_DSR"]
    assert gate.status == "fail"
    details = family_deflated_sharpe(group[0], ledger, {1: demo})
    assert details.expected_best is not None
    again = probabilistic_sharpe(
        gate.reason_args["sharpe_required"] / 252**0.5,
        details.expected_best / 252**0.5,
        n_obs=details.n_obs,
        skewness=details.skewness or 0,
        kurtosis=details.kurtosis or 0,
    )
    assert again == pytest.approx(0.95, abs=1e-6)


def test_one_config_can_find_evidence() -> None:
    market = trending()
    only = config(market, params={"fast": 5, "slow": 20})
    report = audit(only, filled(market, [only]), {1: market}, **FAST)
    assert report.verdict == "EVIDENCE_FOUND"
    assert report.n_trials == 1
    assert by_id(report)["G4_PBO"].status == "not_applicable"


def test_buy_and_hold_is_inconclusive(demo: Market) -> None:
    only = config(demo, strategy="buy_hold", params={})
    report = audit(only, filled(demo, [only]), {1: demo}, **FAST)
    gates = by_id(report)
    assert report.verdict == "INCONCLUSIVE"
    assert gates["G1_DATA"].value == {"days": 999, "entries": 1, "held_share": 1.0}
    assert gates["G1_DATA"].reason_args["days_status"] == "pass"
    assert gates["G8_SENSITIVITY"].status == "not_applicable"
    assert codes(report) == ["FEW_ENTRIES"]


@pytest.mark.filterwarnings("ignore::RuntimeWarning")  # the deviation of a single return
@pytest.mark.parametrize("days", [2, 61, 300])
def test_every_gate_is_computed_for_little_data(demo: Market, days: int) -> None:
    only = config(demo, days=days)
    report = audit(only, filled(demo, [only]), {1: demo}, **FAST)
    assert len(report.gates) == 8
    assert report.verdict == "INCONCLUSIVE"
    json.dumps(report.as_dict(), allow_nan=False)


@pytest.mark.parametrize("code", STRATEGIES)
def test_every_built_in_strategy_passes_look_ahead(demo: Market, code: str) -> None:
    middle = {item.name: item.minimum + 1 for item in STRATEGIES[code].parameters}
    only = config(demo, days=400, strategy=code, params=middle)
    report = audit(only, filled(demo, [only]), {1: demo}, **FAST)
    assert by_id(report)["G2_LOOK_AHEAD"].status == "pass"
    assert report.config["g2_days_checked"] == 399


def test_dividend_gaps_do_not_change_the_verdict(demo: Market, group: list[Config]) -> None:
    ledger = filled(demo, group)
    days = demo.prices.index
    first, last = days[-1_252].date(), days[-1].date()  # with the warm-up
    one = timedelta(days=1)
    inside = [
        DividendGap("DM01", date(2000, 1, 1), first, 1),
        DividendGap("DM01", last, last + 30 * one, 2),
    ]
    outside = [
        DividendGap("DM01", date(2000, 1, 1), first - one, 3),
        DividendGap("DM01", last + one, last + 30 * one, 4),
        DividendGap("DM02", first, last, 5),
    ]
    without = audit(group[0], ledger, {1: demo}, **FAST)
    report = audit(group[0], ledger, {1: demo}, dividend_gaps=inside + outside, **FAST)
    assert [item.args for item in report.warnings if item.code == "DIVIDEND_GAP"] == [
        {
            "symbol": "DM01",
            "start": gap.start.isoformat(),
            "end": gap.end.isoformat(),
            "missing": gap.missing,
        }
        for gap in inside
    ]
    assert replace(report, warnings=without.warnings) == without
    assert "DIVIDEND_GAP" not in codes(without)


def test_trial_warnings(demo: Market, group: list[Config]) -> None:
    other_days = [replace(member, start=demo.prices.index[-900]) for member in group[:2]]
    other_asset = replace(group[0], instrument_ids=(2,), start=demo.prices.index[-900])
    other_costs = replace(group[0], rf=0.03)  # the same window
    ledger = filled(demo, [*group, *other_days, other_costs], external=7)
    second = replace(demo, instrument_id=2, symbol="DM02")
    record_trials(ledger, [other_asset], second)

    report = audit(group[0], ledger, {1: demo, 2: second}, **FAST)
    found = {item.code: item.args for item in report.warnings}
    assert found["TRIALS_OUTSIDE_WINDOW"] == {"trials": 2}
    assert found["EXTERNAL_TRIALS_WITHOUT_SHARPE"] == {"trials": 7}
    assert report.n_trials == 12 + 2 + 1 + 1 + 7


@pytest.mark.parametrize(("entries", "warned"), [(9, True), (10, False)])
def test_few_entries(
    demo: Market, monkeypatch: pytest.MonkeyPatch, entries: int, warned: bool
) -> None:
    from quanttouchstone.audit import report as module

    only = config(demo)
    real = module.evaluate(only, demo)
    trades = (real.backtest.trades * 10)[:entries]
    changed = replace(real, backtest=replace(real.backtest, trades=trades))
    monkeypatch.setattr(module, "evaluate", lambda *_: changed)
    report = audit(only, filled(demo, [only]), {1: demo}, **FAST)
    assert ("FEW_ENTRIES" in codes(report)) == warned


def test_audit_best_takes_the_best_of_the_group(demo: Market, group: list[Config]) -> None:
    ledger = filled(demo, group)
    best = max(ledger.rows, key=lambda row: row.sharpe_per_period or -np.inf).config
    assert best != group[0]
    assert audit_best(group, demo, **FAST) == audit(best, ledger, {1: demo}, **FAST)


def test_audit_best_of_a_group_without_a_sharpe_ratio(demo: Market) -> None:
    group = [config(demo, days=30, params={"fast": 5, "slow": slow}) for slow in (20, 30)]
    report = audit_best(group, demo, **FAST)
    assert report == audit(group[0], filled(demo, group), {1: demo}, **FAST)
    assert (report.verdict, report.n_trials) == ("INCONCLUSIVE", 2)


def test_wrong_input(demo: Market, group: list[Config]) -> None:
    ledger = filled(demo, group[:2])
    with pytest.raises(ValueError, match="must contain the config"):
        audit(group[5], ledger, {1: demo})
    with pytest.raises(ValueError, match="rounds must be at least 1"):
        audit(group[0], ledger, {1: demo}, rounds=0)
    with pytest.raises(ValueError, match="at least one config"):
        audit_best([], demo)

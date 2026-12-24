"""The calibration of the audit (spec 12, section 4).

The tests marked `slow` break the audit on purpose and check that the calibration then fails. They
run in the `calibration` workflow, not in `make test`: see spec 12, section 1.
"""

import json
import os
import pickle
from collections.abc import Callable
from dataclasses import replace
from typing import Any

import numpy as np
import pandas as pd
import pytest
from quanttouchstone import provenance
from quanttouchstone.audit import calibration as module
from quanttouchstone.audit import gates, report
from quanttouchstone.audit.calibration import (
    BUILT_IN,
    CHEATS,
    FULL,
    SCENARIOS,
    Calibration,
    LookAheadCheck,
    Settings,
    calibrate,
    markdown,
    scenario,
    upper_bound,
)
from quanttouchstone.audit.gates import GATES, Gate
from quanttouchstone.audit.simulated import SimulatedAudits
from quanttouchstone.backtest.strategies import STRATEGIES
from quanttouchstone.montecarlo import permutation

TINY = Settings(random_markets=2, trend_markets=1, look_ahead_markets=1, rounds=50)
SMALL = Settings(random_markets=100, trend_markets=100, look_ahead_markets=1)


@pytest.fixture(scope="module")
def tiny() -> Calibration:
    return calibrate(TINY)


def criterion(result: Calibration, name: str) -> Any:
    (found,) = (item for item in result.criteria if item.name == name)
    return found


def failed(result: Calibration) -> set[str]:
    return {item.name for item in result.criteria if not item.passed}


def outcome(audits: SimulatedAudits, *, markets: int, **changes: float) -> SimulatedAudits:
    """The same audits with other shares."""
    rates = audits.pass_rates | {"G1_DATA": 0.97, "G5_PERMUTATION": 0.06}
    rates |= {name: share for name, share in changes.items() if name in GATES}
    evidence = changes.get("evidence", 0.0)
    verdicts = {"NO_EVIDENCE": 1 - evidence, "EVIDENCE_FOUND": evidence}
    return replace(audits, markets=markets, pass_rates=rates, verdicts=audits.verdicts | verdicts)


@pytest.fixture
def good(tiny: Calibration) -> Calibration:
    """What a full run looks like if everything is right."""
    found = {"gbm": 0.038, "regime": 0.0}
    found |= {"trend_0.8": 0.012, "trend_1.6": 0.04, "trend_2.4": 0.166, "trend_3.2": 0.25}
    audits = {
        name: outcome(old, markets=1_000 if name in module.RANDOM else 500, evidence=found[name])
        for name, old in tiny.audits.items()
    }
    return replace(
        tiny,
        settings=FULL,
        audits=audits,
        cheats=dict.fromkeys(CHEATS, LookAheadCheck(400, 400)),
        built_in=dict.fromkeys(BUILT_IN, LookAheadCheck(400, 0)),
    )


@pytest.mark.parametrize(
    ("found", "expected"),
    [(0, 0.0029912495), (4, 0.0091299526), (38, 0.0495128703), (39, 0.0506340068)],
)
def test_upper_bound(found: int, expected: float) -> None:
    assert upper_bound(found, 1_000) == pytest.approx(expected, rel=1e-6)


def test_upper_bound_at_the_edges() -> None:
    assert upper_bound(5, 5) == 1
    assert upper_bound(0, 1) == pytest.approx(0.95)
    with pytest.raises(ValueError, match="at most total"):
        upper_bound(6, 5)


def test_the_full_run_is_that_of_the_spec() -> None:
    assert Settings(1_000, 500, 200, 1_000, 42) == FULL
    assert [sharpe for _, sharpe in SCENARIOS.values()] == [0, 0, 0.8, 1.6, 2.4, 3.2]
    assert len(CHEATS) == 5
    assert set(BUILT_IN) == set(STRATEGIES)


def test_settings_of_every_market(tiny: Calibration) -> None:
    for name, audits in tiny.audits.items():
        assert (audits.model, audits.trend_sharpe) == SCENARIOS[name]
        assert audits.markets == (2 if name in module.RANDOM else 1)
        assert audits.configs == 64
        assert (audits.days, audits.warm_up_days) == (1_503, 252)  # 1,250 days with a return
        assert audits.volatility == pytest.approx(0.01 * 252**0.5, rel=1e-12)
        assert (audits.rf, audits.rounds, audits.seed, audits.g2_cuts) == (0.02, 50, 42, "all")
        assert audits.pass_rates["G2_LOOK_AHEAD"] == 1
    costs = module.COSTS
    assert costs.per_side == pytest.approx(0.0005)


def test_look_ahead_on_every_market(tiny: Calibration) -> None:
    assert tuple(tiny.cheats) == tuple(CHEATS)
    assert tuple(tiny.built_in) == tuple(BUILT_IN)
    for check in tiny.cheats.values():
        assert 1 <= check.markets <= 2
        assert check.invalid == check.markets
    assert set(tiny.built_in.values()) == {LookAheadCheck(markets=2, invalid=0)}


def test_a_cheat_that_changes_nothing_is_not_counted(monkeypatch: pytest.MonkeyPatch) -> None:
    """No day of a very calm market falls by 2.5%."""
    simulate = module.simulate_market

    def calm(model: Any, **options: Any) -> pd.DataFrame:
        return simulate(model, **(options | {"volatility": 0.01}))

    monkeypatch.setattr(module, "simulate_market", calm)
    cheats, _ = module._check_market(("gbm", 1))
    assert cheats["sma_avoids_crashes"] is None
    assert cheats["sma_keeps_winners"] is True


def test_the_number_of_processes_does_not_change_the_result(tiny: Calibration) -> None:
    other = calibrate(TINY, processes=3)
    assert other == tiny
    assert (tiny.processes, other.processes) == (1, 3)
    assert set(tiny.seconds) == {*SCENARIOS, "look_ahead"}


def test_all_criteria_pass(good: Calibration) -> None:
    assert failed(good) == set()
    assert good.passed
    assert good.complete
    assert good.low_p_values == pytest.approx(0.06)
    assert len(good.criteria) == 7 + 5 + 8


@pytest.mark.parametrize(
    ("name", "changes", "expected"),
    [
        ("gbm", {"evidence": 0.039}, {"evidence_gbm"}),
        ("regime", {"evidence": 0.039}, {"evidence_regime"}),
        ("gbm", {"G1_DATA": 0.79}, {"data_gbm"}),
        ("regime", {"G1_DATA": 0.79}, {"data_regime"}),
        ("regime", {"G5_PERMUTATION": 0.099}, set()),  # both together are below 8%
        ("regime", {"G5_PERMUTATION": 0.101}, {"p_value"}),
        ("trend_1.6", {"evidence": 0.012}, {"trend_increasing"}),
        ("trend_3.2", {"evidence": 0.248}, {"trend_strongest"}),
    ],
)
def test_each_criterion_can_fail(
    good: Calibration, name: str, changes: dict[str, float], expected: set[str]
) -> None:
    markets = good.audits[name].markets
    evidence = {"evidence": good.audits[name].verdicts["EVIDENCE_FOUND"]}
    changed = outcome(good.audits[name], markets=markets, **(evidence | changes))
    result = replace(good, audits=good.audits | {name: changed})
    assert failed(result) == expected
    assert result.passed == (not expected)


def test_look_ahead_criteria_can_fail(good: Calibration) -> None:
    missed = replace(good, cheats=good.cheats | {"shifted_sma": LookAheadCheck(400, 399)})
    assert failed(missed) == {"cheat_shifted_sma"}
    nothing = replace(good, cheats=good.cheats | {"shifted_sma": LookAheadCheck(0, 0)})
    assert failed(nothing) == {"cheat_shifted_sma"}
    accused = replace(good, built_in=good.built_in | {"macd": LookAheadCheck(400, 1)})
    assert failed(accused) == {"built_in_macd"}


def test_json(tiny: Calibration) -> None:
    content = json.loads(json.dumps(tiny.as_dict(), allow_nan=False))
    assert content["complete"] is False
    assert content["passed"] is tiny.passed
    assert content["code_version"] == provenance.CODE_VERSION
    assert content["settings"]["seed"] == 42
    assert set(content["seconds"]) == {*SCENARIOS, "look_ahead"}
    assert set(content["upper_bounds"]) == set(SCENARIOS)
    for audits in content["audits"].values():
        assert set(audits["pass_rates"]) == set(GATES)
        assert set(audits["verdicts"]) == set(gates.VERDICTS)


def test_markdown(good: Calibration, tiny: Calibration) -> None:
    full, short = markdown(good), markdown(tiny)
    assert "**ผลรวม: ผ่าน**" in full
    assert "แบบย่อ" not in full
    assert "แบบย่อ ใช้แทนชุดเต็มไม่ได้" in short
    assert "**ผลรวม: ไม่ผ่าน**" in short  # two markets cannot prove a rate below 5%
    for text in (full, short):
        assert provenance.CODE_VERSION in text
        assert "seed: 42" in text
        for name in (*CHEATS, *BUILT_IN, *gates.VERDICTS):
            assert f"`{name}`" in text


def test_a_config_can_be_sent_to_another_process(tiny: Calibration) -> None:
    config = module.Config(
        "random", {"hold": 5}, (1,), "2020-01-01", "2021-01-01", module.COSTS, 0.02, seed=3
    )
    copy = pickle.loads(pickle.dumps(config))  # noqa: S301
    assert copy == config
    assert copy.config_hash == config.config_hash


@pytest.fixture(scope="module")
def small() -> Calibration:
    """The audit as it is."""
    return calibrate(SMALL, processes=os.process_cpu_count() or 1)


def old_data_gate(monkeypatch: pytest.MonkeyPatch) -> None:
    """The limit of spec v1.1."""
    monkeypatch.setattr(gates, "MIN_ENTRIES", 30)


def wrong_shifts(monkeypatch: pytest.MonkeyPatch) -> None:
    """Shifts within the lookback, which pair a signal with the returns that made it."""

    def shifts(first: int, last: int, rounds: int, seed: int) -> np.ndarray:
        return np.arange(1, first - permutation.MARGIN)

    monkeypatch.setattr(permutation, "_shifts", shifts)


def no_luck_gates(monkeypatch: pytest.MonkeyPatch) -> None:
    """G3 and G5 always pass."""
    monkeypatch.setattr(report, "dsr_gate", lambda result: Gate("G3_DSR", "pass", 1.0))
    monkeypatch.setattr(
        report, "permutation_gate", lambda result: Gate("G5_PERMUTATION", "pass", 0.0)
    )


@pytest.mark.slow
@pytest.mark.parametrize(
    ("break_it", "name", "expected"),
    [
        (old_data_gate, "gbm", "data_gbm"),
        (wrong_shifts, "trend_3.2", "trend_strongest"),
        (no_luck_gates, "gbm", "evidence_gbm"),
    ],
)
def test_a_broken_audit_fails(
    small: Calibration,
    monkeypatch: pytest.MonkeyPatch,
    break_it: Callable[[pytest.MonkeyPatch], None],
    name: str,
    expected: str,
) -> None:
    """On the same markets, so only the defect makes the difference."""
    assert criterion(small, expected).passed
    break_it(monkeypatch)
    broken = replace(small, audits=small.audits | {name: scenario(name, SMALL)})
    print(expected, criterion(small, expected).value, "->", criterion(broken, expected).value)
    assert not criterion(broken, expected).passed
    assert not broken.passed

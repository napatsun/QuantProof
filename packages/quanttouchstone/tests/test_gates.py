"""The gates at their limits, their reasons and the verdict (spec 07, sections 9.1 to 9.3)."""

import json
import math
import re
from dataclasses import replace
from pathlib import Path
from typing import Any, get_args

import numpy as np
import pandas as pd
import pytest
from quanttouchstone.audit import gates as module
from quanttouchstone.audit.deflated_sharpe import DeflatedSharpe, deflated_sharpe
from quanttouchstone.audit.gates import (
    GATES,
    REASONS,
    THRESHOLDS,
    VERDICTS,
    Gate,
    cost_stress_gate,
    data_gate,
    dsr_gate,
    look_ahead_gate,
    pbo_gate,
    permutation_gate,
    sensitivity_gate,
    verdict,
    walk_forward_gate,
)
from quanttouchstone.audit.look_ahead import LookAhead
from quanttouchstone.audit.overfitting import Overfitting, cscv
from quanttouchstone.audit.report import WARNINGS
from quanttouchstone.backtest import US_COSTS
from quanttouchstone.backtest.configs import Config
from quanttouchstone.backtest.validation import (
    Evaluation,
    Market,
    Sensitivity,
    WalkForward,
    evaluate,
    sensitivity,
    walk_forward,
)
from quanttouchstone.montecarlo.markets import simulate_market
from quanttouchstone.montecarlo.permutation import Permutation, permutation
from quanttouchstone.montecarlo.stress import CostStress, cost_stress

MESSAGES = Path(__file__).parents[3] / "apps/web/messages"
BELOW = -math.inf


def below(value: float) -> float:
    return math.nextafter(value, BELOW)


def above(value: float) -> float:
    return math.nextafter(value, math.inf)


@pytest.fixture(scope="module")
def market() -> Market:
    prices = simulate_market(
        "gbm", days=900, volatility=0.16, mean_return=0.05, periods_per_year=252, seed=1
    )
    return Market(1, "SIM", "USD", 252, prices)


@pytest.fixture(scope="module")
def config(market: Market) -> Config:
    days = market.prices.index
    params = {"fast": 10, "slow": 50}
    return Config("sma_cross", params, (1,), days[-800], days[-1], US_COSTS, 0.02)


@pytest.fixture(scope="module")
def run(config: Config, market: Market) -> Evaluation:
    return evaluate(config, market)


def with_data(run: Evaluation, *, days: int, entries: int, held: int) -> Evaluation:
    """The same run with other numbers. The first day has no return and is never held."""
    weights = pd.Series([0.0] + [1.0] * held + [0.0] * (days - held))
    trades = (run.backtest.trades * 10)[:entries]
    backtest = replace(run.backtest, weights=weights, trades=trades)
    return replace(run, n_obs=days, backtest=backtest)


# ---------- G1 ----------


@pytest.mark.parametrize(
    ("days", "entries", "held", "failed"),
    [
        (750, 3, 75, set()),  # every condition at its limit, 10%
        (750, 3, 675, set()),  # 90%
        (749, 3, 300, {"days"}),
        (750, 2, 300, {"entries"}),
        (750, 3, 74, {"held"}),
        (750, 3, 676, {"held"}),
        (749, 2, 0, {"days", "entries", "held"}),
    ],
)
def test_data(run: Evaluation, days: int, entries: int, held: int, failed: set[str]) -> None:
    gate = data_gate(with_data(run, days=days, entries=entries, held=held))
    assert gate.value == {"days": days, "entries": entries, "held_share": held / days}
    assert gate.threshold == {"days": 750, "entries": 3, "held_min": 0.1, "held_max": 0.9}
    assert gate.status == ("fail" if failed else "pass")
    if failed:
        status = {name: gate.reason_args[f"{name}_status"] for name in ("days", "entries", "held")}
        assert status == {name: "fail" if name in failed else "pass" for name in status}


@pytest.mark.parametrize(("returns", "status"), [(749, "fail"), (750, "pass")])
def test_days_are_days_with_a_return(
    config: Config, market: Market, returns: int, status: str
) -> None:
    start = market.prices.index[-(returns + 1)]
    result = evaluate(replace(config, start=start), market)
    gate = data_gate(result)
    assert isinstance(gate.value, dict)
    assert gate.value["days"] == returns
    assert gate.value["entries"] == len(result.backtest.trades) >= 3
    held = result.signals.iloc[:-1]  # the last signal is never traded
    assert gate.value["held_share"] == pytest.approx(held.sum() / returns)
    assert gate.status == status


# ---------- G2 to G8 ----------


@pytest.fixture(scope="module")
def deflated() -> DeflatedSharpe:
    returns = pd.Series(np.random.default_rng(1).normal(0.0005, 0.01, 1_000))
    return deflated_sharpe(returns, [0.01, 0.05, None], n_trials=20, periods_per_year=252)


def test_dsr(deflated: DeflatedSharpe) -> None:
    assert dsr_gate(replace(deflated, dsr=0.95)).status == "pass"
    gate = dsr_gate(replace(deflated, dsr=below(0.95)))
    assert (gate.status, gate.threshold, gate.reason_key) == ("fail", 0.95, "audit.dsr.fail")
    assert gate.reason_args == {
        "n_trials": 20,
        "sharpe": deflated.sharpe,
        "sharpe_required": deflated.sharpe_required,
    }


def test_dsr_without_a_value(deflated: DeflatedSharpe) -> None:
    varied = np.random.default_rng(1).normal(0, 0.01, 60)
    cases = {
        "too_few_returns": deflated_sharpe(
            pd.Series(varied[:59]), [], n_trials=1, periods_per_year=252
        ),
        "zero_deviation": deflated_sharpe(
            pd.Series(np.zeros(60)), [], n_trials=1, periods_per_year=252
        ),
        "no_standard_error": replace(deflated, dsr=None, reason="NO_STANDARD_ERROR"),
    }
    for key, result in cases.items():
        gate = dsr_gate(result)
        assert (gate.status, gate.value) == ("skipped", None)
        assert gate.reason_key == f"audit.dsr.{key}"
    assert dsr_gate(cases["too_few_returns"]).reason_args == {"days": 59, "days_required": 60}
    unreachable = dsr_gate(replace(deflated, dsr=0.5, sharpe_required=None))
    assert (unreachable.status, unreachable.reason_key) == ("fail", "audit.dsr.out_of_reach")


def noise(days: int, configs: int = 12) -> pd.DataFrame:
    return pd.DataFrame(np.random.default_rng(1).normal(0, 0.01, (days, configs)))


@pytest.fixture(scope="module")
def pbo() -> Overfitting:
    return cscv(noise(400))


def test_pbo(pbo: Overfitting) -> None:
    gate = pbo_gate(pbo)
    assert (gate.status, gate.value, gate.threshold) == ("info", pbo.pbo, None)
    assert not gate.affects_verdict
    few = pbo_gate(cscv(noise(400, configs=9)))
    assert (few.status, few.reason_args) == (
        "not_applicable",
        {"configs": 9, "configs_required": 10},
    )
    none = pbo_gate(replace(pbo, status="skipped", reason="NO_SPLITS", pbo=None))
    assert (none.status, none.reason_key) == ("skipped", "audit.pbo.no_splits")


@pytest.mark.parametrize(("blocks", "required"), [(10, 120), (16, 128)])
def test_days_that_pbo_needs(blocks: int, required: int) -> None:
    gate = pbo_gate(cscv(noise(required - 1), blocks=blocks))
    assert gate.status == "skipped"
    assert gate.reason_args == {"days": required - 1, "days_required": required}
    assert pbo_gate(cscv(noise(required), blocks=blocks)).status == "info"


@pytest.fixture(scope="module")
def shifted(config: Config, market: Market) -> Permutation:
    return permutation(config, [config], market, seed=1, rounds=50)


def test_permutation(shifted: Permutation) -> None:
    assert permutation_gate(replace(shifted, p_value=0.05)).status == "pass"
    gate = permutation_gate(replace(shifted, p_value=above(0.05)))
    assert (gate.status, gate.threshold) == ("fail", 0.05)
    assert gate.reason_args == {"p_value": above(0.05), "p_value_max": 0.05}
    flat = permutation_gate(replace(shifted, p_value=None, reason="ZERO_DEVIATION"))
    assert (flat.status, flat.reason_key) == ("skipped", "audit.permutation.zero_deviation")


def test_days_that_permutation_needs(config: Config, market: Market) -> None:
    def gate(returns: int) -> Gate:
        short = replace(config, start=market.prices.index[-(returns + 1)])
        return permutation_gate(permutation(short, [short], market, seed=1, rounds=50))

    assert gate(100).reason_args == {
        "shifts": 11,
        "shifts_required": 200,
        "days": 100,
        "days_required": 289,
    }
    assert gate(70).reason_args["shifts"] == 0
    assert gate(288).status == "skipped"
    assert gate(289).status != "skipped"


@pytest.fixture(scope="module")
def forward(config: Config, market: Market) -> WalkForward:
    return walk_forward([config], market)


def test_walk_forward(forward: WalkForward) -> None:
    good = replace(forward, sharpe=0.5, mean_train_sharpe=1.0, efficiency=0.5)
    assert walk_forward_gate(good).status == "pass"
    weak = walk_forward_gate(replace(good, efficiency=below(0.5)))
    assert (weak.status, weak.threshold) == ("fail", 0.5)
    assert weak.reason_key == "audit.walk_forward.fail"
    assert weak.reason_args == {
        "sharpe": 0.5,
        "train_sharpe": 1.0,
        "efficiency": below(0.5),
        "efficiency_required": 0.5,
    }


@pytest.mark.parametrize(
    ("changes", "status", "key"),
    [
        ({"sharpe": None}, "fail", "no_test_sharpe"),
        ({"sharpe": None, "mean_train_sharpe": -1.0}, "fail", "no_test_sharpe"),
        ({"mean_train_sharpe": 0.0}, "fail", "train_not_positive"),
        ({"mean_train_sharpe": -1.0}, "fail", "train_not_positive"),
        ({"sharpe": None, "mean_train_sharpe": None}, "skipped", "no_choice"),
        ({"folds": (), "sharpe": None, "mean_train_sharpe": None}, "skipped", "no_folds"),
    ],
)
def test_walk_forward_without_efficiency(
    forward: WalkForward, changes: dict[str, Any], status: str, key: str
) -> None:
    base = replace(forward, sharpe=0.5, mean_train_sharpe=1.0, efficiency=None)
    gate = walk_forward_gate(replace(base, **changes))
    assert (gate.status, gate.value) == (status, None)
    assert gate.reason_key == f"audit.walk_forward.{key}"


def test_days_that_walk_forward_needs(config: Config, market: Market) -> None:
    def gate(days: int) -> Gate:
        short = replace(config, start=market.prices.index[-days])
        return walk_forward_gate(walk_forward([short], market))

    assert gate(629).reason_args == {"days": 629, "days_required": 630}
    assert gate(629).status == "skipped"
    assert gate(630).status != "skipped"


@pytest.fixture(scope="module")
def stressed(config: Config, market: Market) -> CostStress:
    return cost_stress(config, market, seed=1, rounds=1)


def test_cost_stress(stressed: CostStress) -> None:
    def gate(**changes: Any) -> Gate:
        return cost_stress_gate(replace(stressed, **changes), cost_bps=10)

    assert gate(double_cost_return=above(0)).status == "pass"
    gain = {"break_even_bps": 7.0, "break_even_reason": None}
    thin = gate(double_cost_return=0.0, **gain)
    assert (thin.status, thin.threshold) == ("fail", 0)
    assert thin.reason_args == {"total_return": 0.0, "cost_bps": 10, "break_even_bps": 7.0}
    loss = gate(
        double_cost_return=-0.1, break_even_bps=None, break_even_reason="LOSS_WITHOUT_COSTS"
    )
    assert loss.reason_key == "audit.cost_stress.loss_without_costs"
    idle = gate(double_cost_return=0.0, break_even_bps=None, break_even_reason="NO_TRADES")
    assert (idle.status, idle.reason_key) == ("fail", "audit.cost_stress.no_trades")


@pytest.fixture(scope="module")
def around(config: Config, market: Market) -> Sensitivity:
    return sensitivity(config, market)


def test_sensitivity(around: Sensitivity) -> None:
    ten = replace(around, neighbours=around.neighbours[:10])
    assert sensitivity_gate(replace(ten, positive_share=7 / 10)).status == "pass"
    gate = sensitivity_gate(replace(ten, positive_share=below(0.7)))
    assert (gate.status, gate.threshold) == ("fail", 0.7)
    assert gate.reason_args["neighbours"] == 10
    two = replace(around, neighbours=around.neighbours[:2], positive_share=1.0)
    assert sensitivity_gate(two).status == "pass"
    one = sensitivity_gate(replace(two, neighbours=around.neighbours[:1]))
    assert (one.status, one.reason_args) == (
        "skipped",
        {"neighbours": 1, "neighbours_required": 2},
    )
    none = sensitivity_gate(replace(two, neighbours=(), positive_share=None))
    assert (none.status, none.value) == ("skipped", None)
    fixed = sensitivity_gate(replace(none_of(around), has_parameters=False))
    assert (fixed.status, fixed.reason_key) == (
        "not_applicable",
        "audit.sensitivity.no_parameters",
    )


def none_of(result: Sensitivity) -> Sensitivity:
    return replace(result, neighbours=(), positive_share=None)


# ---------- A gate and its reason ----------


def test_a_gate_that_does_not_pass_needs_a_reason() -> None:
    for status in ("fail", "skipped", "not_applicable", "info"):
        with pytest.raises(ValueError, match="needs a reason"):
            Gate("G3_DSR", status, None)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="and no other"):
        Gate("G3_DSR", "pass", 1.0, "audit.dsr.zero_deviation")
    with pytest.raises(ValueError, match="needs \\['p_value', 'p_value_max'\\]"):
        Gate("G5_PERMUTATION", "fail", 0.1, "audit.permutation.fail", {"p_value": 0.1})


def test_thresholds() -> None:
    assert dict(THRESHOLDS) == {
        "G1_DATA": {"days": 750, "entries": 3, "held_min": 0.1, "held_max": 0.9},
        "G2_LOOK_AHEAD": 0,
        "G3_DSR": 0.95,
        "G4_PBO": None,
        "G5_PERMUTATION": 0.05,
        "G6_WALK_FORWARD": 0.5,
        "G7_COST_STRESS": 0,
        "G8_SENSITIVITY": 0.7,
    }
    assert get_args(module.GateId.__value__) == GATES
    assert get_args(module.Verdict.__value__) == VERDICTS


# ---------- The verdict ----------


def gate_of(name: Any, status: Any) -> Gate:
    reason = None if status == "pass" else "audit.sensitivity.no_parameters"
    return Gate(name, status, None, reason)


def decide(**statuses: str) -> str:
    """The verdict if these gates have these statuses and all others pass."""
    by_number = {"G4": "info", **statuses}
    return verdict(gate_of(name, by_number.get(name[:2], "pass")) for name in GATES)


BAD = ("fail", "skipped")
ORDER = [
    ("INVALID", [("G2", "fail")]),
    (
        "INCONCLUSIVE",
        [
            ("G1", "fail"),
            ("G1", "skipped"),
            ("G2", "skipped"),
            ("G3", "skipped"),
            ("G5", "skipped"),
        ],
    ),
    ("NO_EVIDENCE", [("G3", "fail"), ("G5", "fail")]),
    ("FRAGILE", [(name, status) for name in ("G6", "G7", "G8") for status in BAD]),
]


def test_all_pass() -> None:
    assert decide() == "EVIDENCE_FOUND"


@pytest.mark.parametrize("rank", range(len(ORDER)))
def test_each_problem_and_its_order(rank: int) -> None:
    """A problem decides alone, and also together with any problem of a later rule."""
    expected, problems = ORDER[rank]
    for name, status in problems:
        assert decide(**{name: status}) == expected
        for _, later in ORDER[rank + 1 :]:
            for other, other_status in later:
                if other != name:
                    assert decide(**{name: status, other: other_status}) == expected
        everything = {f"G{number}": "fail" for number in range(3, 9)}
        if rank < 2 and name in ("G1", "G2"):
            assert decide(**(everything | {name: status})) == expected


def test_skipped_beats_failed_among_the_tests_of_luck() -> None:
    assert decide(G3="fail", G5="skipped") == "INCONCLUSIVE"
    assert decide(G3="skipped", G5="fail") == "INCONCLUSIVE"


@pytest.mark.parametrize("name", ["G6", "G7", "G8"])
def test_not_applicable_does_not_lower_the_verdict(name: str) -> None:
    assert decide(**{name: "not_applicable"}) == "EVIDENCE_FOUND"


@pytest.mark.parametrize("status", ["info", "skipped", "not_applicable"])
def test_pbo_never_changes_the_verdict(status: str, pbo: Overfitting) -> None:
    for expected, problems in [*ORDER, ("EVIDENCE_FOUND", [("G4", status)])]:
        assert decide(**{"G4": status, **dict(problems[:1])}) == expected
    for value in (0.0, 0.5, 1.0):
        others = [gate_of(name, "pass") for name in GATES if name != "G4_PBO"]
        assert verdict([*others, pbo_gate(replace(pbo, pbo=value))]) == "EVIDENCE_FOUND"


def test_the_verdict_needs_every_gate() -> None:
    gates = [gate_of(name, "pass") for name in GATES]
    with pytest.raises(ValueError, match="G8_SENSITIVITY missing"):
        verdict(gates[:-1])


# ---------- The texts ----------


FORMATS = {None, "number", "number, ::percent .0", "number, ::.00", "number, ::.0", "select"}


def arguments(text: str) -> dict[str, set[str | None]]:
    """The arguments of an ICU message and their formats. Raises if a brace is not closed."""
    found: dict[str, set[str | None]] = {}
    position = 0
    while (start := text.find("{", position)) >= 0:
        depth, end = 1, start
        while depth:
            end += 1
            depth += {"{": 1, "}": -1}.get(text[end], 0)
        name, _, form = (part.strip() for part in text[start + 1 : end].partition(","))
        if form.startswith("select"):
            assert re.fullmatch(r"select, fail \{[^{}]+\} other \{[^{}]+\}", form), form
            form = "select"
        found.setdefault(name, set()).add(form or None)
        position = end + 1
    assert "}" not in text[position:]
    return found


def load(language: str) -> dict[str, Any]:
    content = json.loads((MESSAGES / f"{language}.json").read_text(encoding="utf-8"))
    messages: dict[str, Any] = content["audit"]
    return messages


def reasons(language: str) -> dict[str, dict[str, str]]:
    return {
        f"audit.{gate}.{case}": parts
        for gate, cases in load(language).items()
        if gate != "warnings"
        for case, parts in cases.items()
    }


@pytest.mark.parametrize("language", ["th", "en"])
def test_every_reason_has_three_texts_with_its_arguments(language: str) -> None:
    messages = reasons(language)
    assert set(messages) == set(REASONS)
    for key, parts in messages.items():
        assert list(parts) == ["what", "meaning", "required"], key
        assert all(text.strip() for text in parts.values()), key
        used = [arguments(text) for text in parts.values()]
        assert set().union(*used) == REASONS[key], key
        assert set().union(*(form for one in used for form in one.values())) <= FORMATS, key


@pytest.mark.parametrize("language", ["th", "en"])
def test_every_warning_has_a_text_with_its_arguments(language: str) -> None:
    messages = load(language)["warnings"]
    assert {code: set(arguments(text)) for code, text in messages.items()} == {
        code: set(names) for code, names in WARNINGS.items()
    }


def test_both_languages_use_the_same_arguments_in_the_same_part() -> None:
    thai, english = reasons("th"), reasons("en")
    for key, parts in thai.items():
        for part, text in parts.items():
            assert arguments(text) == arguments(english[key][part]), (key, part)
    thai_warnings, english_warnings = load("th")["warnings"], load("en")["warnings"]
    for code, text in thai_warnings.items():
        assert arguments(text) == arguments(english_warnings[code]), code


def test_texts_promise_nothing() -> None:
    for language in ("th", "en"):
        text = (MESSAGES / f"{language}.json").read_text(encoding="utf-8")
        for word in ("การันตี", "ควรซื้อ", "ควรขาย", "<", "'"):  # the last two are special in ICU
            assert word not in text


def test_look_ahead_dates() -> None:
    day = pd.Timestamp("2024-03-12")
    gate = look_ahead_gate(LookAhead(2, day, day, 40, 999, "sample"))
    assert (gate.value, gate.threshold) == (2, 0)
    assert gate.reason_args["cut_date"] == "2024-03-12"

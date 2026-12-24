"""The eight gates and the verdict (spec 07, section 9).

Each function turns a finished result into a `Gate`. No statistic is computed here. A gate that
does not pass has a reason with its numbers. The texts are in apps/web/messages, in three parts:
what happened, what it means and what is needed to pass.
"""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Literal

from quanttouchstone.audit.deflated_sharpe import REQUIRED_DSR, DeflatedSharpe
from quanttouchstone.audit.look_ahead import LookAhead
from quanttouchstone.audit.overfitting import MIN_CONFIGS, Overfitting
from quanttouchstone.backtest.validation import (
    TEST_DAYS,
    TRAIN_DAYS,
    Evaluation,
    Sensitivity,
    WalkForward,
)
from quanttouchstone.metrics import MIN_RETURNS
from quanttouchstone.montecarlo.permutation import MARGIN, MIN_SHIFTS, Permutation
from quanttouchstone.montecarlo.stress import CostStress

__all__ = [
    "GATES",
    "REASONS",
    "THRESHOLDS",
    "VERDICTS",
    "Gate",
    "GateId",
    "Status",
    "Verdict",
    "cost_stress_gate",
    "data_gate",
    "dsr_gate",
    "look_ahead_gate",
    "pbo_gate",
    "permutation_gate",
    "sensitivity_gate",
    "verdict",
    "walk_forward_gate",
]

type GateId = Literal[
    "G1_DATA",
    "G2_LOOK_AHEAD",
    "G3_DSR",
    "G4_PBO",
    "G5_PERMUTATION",
    "G6_WALK_FORWARD",
    "G7_COST_STRESS",
    "G8_SENSITIVITY",
]
type Status = Literal["pass", "fail", "skipped", "not_applicable", "info"]
type Verdict = Literal["INVALID", "INCONCLUSIVE", "NO_EVIDENCE", "FRAGILE", "EVIDENCE_FOUND"]
type Value = float | dict[str, float] | None
type Argument = float | str | None

VERDICTS: tuple[Verdict, ...] = (
    "INVALID",
    "INCONCLUSIVE",
    "NO_EVIDENCE",
    "FRAGILE",
    "EVIDENCE_FOUND",
)

MIN_DAYS = 750  # days with a return
MIN_ENTRIES = 3
HELD_SHARE = (0.1, 0.9)
MAX_P_VALUE = 0.05
MIN_EFFICIENCY = 0.5
MIN_POSITIVE_SHARE = 0.7
MIN_NEIGHBOURS = 2

# G2 and G7 are special: no changed signal at all, and a total return above 0, not equal to it.
# G4 has no threshold, because it is for information only.
THRESHOLDS: Mapping[GateId, Value] = MappingProxyType(
    {
        "G1_DATA": {
            "days": MIN_DAYS,
            "entries": MIN_ENTRIES,
            "held_min": HELD_SHARE[0],
            "held_max": HELD_SHARE[1],
        },
        "G2_LOOK_AHEAD": 0,
        "G3_DSR": REQUIRED_DSR,
        "G4_PBO": None,
        "G5_PERMUTATION": MAX_P_VALUE,
        "G6_WALK_FORWARD": MIN_EFFICIENCY,
        "G7_COST_STRESS": 0,
        "G8_SENSITIVITY": MIN_POSITIVE_SHARE,
    }
)
GATES: tuple[GateId, ...] = tuple(THRESHOLDS)

# Every reason and the names of its arguments. A test compares them with the texts.
REASONS: Mapping[str, frozenset[str]] = MappingProxyType(
    {
        f"audit.{key}": frozenset(names.split())
        for key, names in {
            "data.fail": "days days_required days_status entries entries_required entries_status "
            "held_share held_min held_max held_status",
            "look_ahead.fail": "signal_date cut_date changed checked",
            "dsr.fail": "n_trials sharpe sharpe_required",
            "dsr.out_of_reach": "n_trials sharpe kurtosis",
            "dsr.too_few_returns": "days days_required",
            "dsr.zero_deviation": "",
            "dsr.no_standard_error": "sharpe skewness kurtosis",
            "pbo.info": "pbo configs",
            "pbo.too_few_configs": "configs configs_required",
            "pbo.too_few_days": "days days_required",
            "pbo.no_splits": "configs",
            "permutation.fail": "p_value p_value_max",
            "permutation.zero_deviation": "",
            "permutation.too_few_shifts": "shifts shifts_required days days_required",
            "walk_forward.fail": "sharpe train_sharpe efficiency efficiency_required",
            "walk_forward.no_test_sharpe": "folds efficiency_required",
            "walk_forward.train_not_positive": "sharpe train_sharpe efficiency_required",
            "walk_forward.no_folds": "days days_required",
            "walk_forward.no_choice": "folds",
            "cost_stress.fail": "total_return cost_bps break_even_bps",
            "cost_stress.no_trades": "",
            "cost_stress.loss_without_costs": "total_return cost_bps",
            "sensitivity.fail": "positive_share share_required neighbours",
            "sensitivity.no_parameters": "",
            "sensitivity.too_few_neighbours": "neighbours neighbours_required",
        }.items()
    }
)


@dataclass(frozen=True)
class Gate:
    id: GateId
    status: Status
    """`skipped`: it should be checked, but there is too little data. `not_applicable`: it has
    nothing to do with this strategy."""
    value: Value
    """None if it could not be computed. G1 has one value for each of its three conditions."""
    reason_key: str | None = None
    """Only None for `pass`."""
    reason_args: dict[str, Argument] = field(default_factory=dict)
    threshold: Value = field(init=False)
    affects_verdict: bool = field(init=False)

    def __post_init__(self) -> None:
        if (self.status == "pass") != (self.reason_key is None):
            raise ValueError("every gate that does not pass needs a reason, and no other")
        if self.reason_key is not None and set(self.reason_args) != REASONS[self.reason_key]:
            raise ValueError(f"{self.reason_key} needs {sorted(REASONS[self.reason_key])}")
        limit = THRESHOLDS[self.id]
        object.__setattr__(self, "threshold", dict(limit) if isinstance(limit, dict) else limit)
        object.__setattr__(self, "affects_verdict", self.id != "G4_PBO")


def verdict(gates: Iterable[Gate]) -> Verdict:
    """The first rule of spec 07, section 9.2 that fits.

    All eight gates are needed. Only a failed G2 is enough on its own, for a strategy that is not
    in the registry.
    """
    status = {gate.id: gate.status for gate in gates}
    if status.get("G2_LOOK_AHEAD") == "fail":
        return "INVALID"
    if missing := [gate for gate in GATES if gate not in status]:
        raise ValueError(f"the verdict needs every gate: {', '.join(missing)} missing")
    luck = {status["G3_DSR"], status["G5_PERMUTATION"]}
    data = {status["G1_DATA"], status["G2_LOOK_AHEAD"]}
    if data & {"fail", "skipped"} or "skipped" in luck:
        return "INCONCLUSIVE"
    if "fail" in luck:
        return "NO_EVIDENCE"
    strength = {status["G6_WALK_FORWARD"], status["G7_COST_STRESS"], status["G8_SENSITIVITY"]}
    if strength & {"fail", "skipped"}:
        return "FRAGILE"
    return "EVIDENCE_FOUND"


def data_gate(run: Evaluation) -> Gate:
    """G1: enough days, entries and changes between the asset and cash."""
    days = run.n_obs
    entries = len(run.backtest.trades)
    held_share = float(run.backtest.weights.iloc[1:].mean())  # the first day has no return
    value: dict[str, float] = {"days": days, "entries": entries, "held_share": held_share}
    passed = {
        "days_status": days >= MIN_DAYS,
        "entries_status": entries >= MIN_ENTRIES,
        "held_status": HELD_SHARE[0] <= held_share <= HELD_SHARE[1],
    }
    if all(passed.values()):
        return Gate("G1_DATA", "pass", value)
    return Gate(
        "G1_DATA",
        "fail",
        value,
        "audit.data.fail",
        {
            **value,
            "days_required": MIN_DAYS,
            "entries_required": MIN_ENTRIES,
            "held_min": HELD_SHARE[0],
            "held_max": HELD_SHARE[1],
            **{name: "pass" if good else "fail" for name, good in passed.items()},
        },
    )


def look_ahead_gate(result: LookAhead) -> Gate:
    """G2: no signal uses a later price."""
    if result.first_cut is None or result.first_signal is None:
        return Gate("G2_LOOK_AHEAD", "pass", result.changed)
    return Gate(
        "G2_LOOK_AHEAD",
        "fail",
        result.changed,
        "audit.look_ahead.fail",
        {
            "signal_date": result.first_signal.date().isoformat(),
            "cut_date": result.first_cut.date().isoformat(),
            "changed": result.changed,
            "checked": result.checked,
        },
    )


def dsr_gate(result: DeflatedSharpe) -> Gate:
    """G3: better than the best of N lucky tries."""
    args: dict[str, Argument]
    if result.dsr is None:
        if result.reason == "TOO_FEW_RETURNS":
            key, args = "too_few_returns", {"days": result.n_obs, "days_required": MIN_RETURNS}
        elif result.reason == "ZERO_DEVIATION":
            key, args = "zero_deviation", {}
        else:
            key = "no_standard_error"
            args = {
                "sharpe": result.sharpe,
                "skewness": result.skewness,
                "kurtosis": result.kurtosis,
            }
        return Gate("G3_DSR", "skipped", None, f"audit.dsr.{key}", args)
    if result.dsr >= REQUIRED_DSR:
        return Gate("G3_DSR", "pass", result.dsr)
    args = {"n_trials": result.n_trials, "sharpe": result.sharpe}
    if result.sharpe_required is None:
        key, args = "out_of_reach", {**args, "kurtosis": result.kurtosis}
    else:
        key, args = "fail", {**args, "sharpe_required": result.sharpe_required}
    return Gate("G3_DSR", "fail", result.dsr, f"audit.dsr.{key}", args)


def pbo_gate(result: Overfitting) -> Gate:
    """G4: for information only."""
    args: dict[str, Argument] = {"configs": result.configs}
    if result.reason == "TOO_FEW_CONFIGS":
        key, args = "too_few_configs", {**args, "configs_required": MIN_CONFIGS}
    elif result.reason == "TOO_FEW_DAYS":
        block = -(-2 * MIN_RETURNS // result.blocks)  # rounded up
        key = "too_few_days"
        args = {
            "days": result.days + result.dropped_days,
            "days_required": block * result.blocks,
        }
    elif result.reason == "NO_SPLITS":
        key = "no_splits"
    else:
        key, args = "info", {**args, "pbo": result.pbo}
    return Gate("G4_PBO", result.status, result.pbo, f"audit.pbo.{key}", args)


def permutation_gate(result: Permutation) -> Gate:
    """G5: the timing is better than the same positions on shifted days."""
    if result.p_value is None:
        if result.reason == "ZERO_DEVIATION":
            return Gate("G5_PERMUTATION", "skipped", None, "audit.permutation.zero_deviation")
        days = result.last_shift + MARGIN
        shifts = result.last_shift - result.first_shift + 1
        return Gate(
            "G5_PERMUTATION",
            "skipped",
            None,
            "audit.permutation.too_few_shifts",
            {
                "shifts": max(0, shifts),
                "shifts_required": MIN_SHIFTS,
                "days": days,
                "days_required": days + MIN_SHIFTS - shifts,
            },
        )
    if result.p_value <= MAX_P_VALUE:
        return Gate("G5_PERMUTATION", "pass", result.p_value)
    return Gate(
        "G5_PERMUTATION",
        "fail",
        result.p_value,
        "audit.permutation.fail",
        {"p_value": result.p_value, "p_value_max": MAX_P_VALUE},
    )


def walk_forward_gate(result: WalkForward) -> Gate:
    """G6: the choice still works on days that it has not seen.

    An efficiency of at least 0.5 also means a Sharpe ratio above 0, because the efficiency only
    exists if the mean Sharpe ratio of the training is above 0.
    """
    folds = len(result.folds)
    if not folds:
        args: dict[str, Argument] = {
            "days": result.unused_days,
            "days_required": TRAIN_DAYS + TEST_DAYS,
        }
        return Gate("G6_WALK_FORWARD", "skipped", None, "audit.walk_forward.no_folds", args)
    if result.mean_train_sharpe is None:
        args = {"folds": folds}
        return Gate("G6_WALK_FORWARD", "skipped", None, "audit.walk_forward.no_choice", args)

    efficiency = result.efficiency
    if efficiency is not None and efficiency >= MIN_EFFICIENCY:
        return Gate("G6_WALK_FORWARD", "pass", efficiency)
    args = {"efficiency_required": MIN_EFFICIENCY}
    if result.sharpe is None:
        key, args = "no_test_sharpe", {**args, "folds": folds}
    else:
        args |= {"sharpe": result.sharpe, "train_sharpe": result.mean_train_sharpe}
        if efficiency is None:
            key = "train_not_positive"
        else:
            key, args = "fail", {**args, "efficiency": efficiency}
    return Gate("G6_WALK_FORWARD", "fail", efficiency, f"audit.walk_forward.{key}", args)


def cost_stress_gate(result: CostStress, *, cost_bps: float) -> Gate:
    """G7: still a gain with twice the costs. `cost_bps` is the doubled cost of one side."""
    total = result.double_cost_return
    if total > 0:
        return Gate("G7_COST_STRESS", "pass", total)
    args: dict[str, Argument] = {"total_return": total, "cost_bps": cost_bps}
    if result.break_even_reason == "NO_TRADES":
        key, args = "no_trades", {}
    elif result.break_even_reason == "LOSS_WITHOUT_COSTS":
        key = "loss_without_costs"
    else:
        key, args = "fail", {**args, "break_even_bps": result.break_even_bps}
    return Gate("G7_COST_STRESS", "fail", total, f"audit.cost_stress.{key}", args)


def sensitivity_gate(result: Sensitivity) -> Gate:
    """G8: similar parameters work too."""
    share = result.positive_share
    neighbours = len(result.neighbours)
    if not result.has_parameters:
        return Gate("G8_SENSITIVITY", "not_applicable", None, "audit.sensitivity.no_parameters")
    if share is None or neighbours < MIN_NEIGHBOURS:
        return Gate(
            "G8_SENSITIVITY",
            "skipped",
            share,
            "audit.sensitivity.too_few_neighbours",
            {"neighbours": neighbours, "neighbours_required": MIN_NEIGHBOURS},
        )
    if share >= MIN_POSITIVE_SHARE:
        return Gate("G8_SENSITIVITY", "pass", share)
    return Gate(
        "G8_SENSITIVITY",
        "fail",
        share,
        "audit.sensitivity.fail",
        {
            "positive_share": share,
            "share_required": MIN_POSITIVE_SHARE,
            "neighbours": neighbours,
        },
    )

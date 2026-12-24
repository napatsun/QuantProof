"""One set of choices for a backtest, parameter grids and neighbours (spec 04, 05 and 07).

A `Config` is what counts as one trial. Two configs with the same `config_hash` are the same trial.
"""

import itertools
import json
import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, fields, replace
from datetime import date
from functools import cached_property
from hashlib import sha256
from types import MappingProxyType
from typing import Any

import pandas as pd

from quanttouchstone.backtest import BacktestError, Costs
from quanttouchstone.backtest.strategies import DECIMALS, STRATEGIES, ParameterError, Strategy
from quanttouchstone.indicators._checks import whole_number

__all__ = [
    "MAX_GRID",
    "RATE_SERIES",
    "Config",
    "Grid",
    "Neighbours",
    "comparison_group",
    "neighbours",
    "parameter_grid",
]

RATE_SERIES = "UST13W"
MAX_GRID = 2_000  # spec 02, section 6: the limit of `local`. `hosted` passes its own.
STEPS = (-20, -10, 10, 20)  # percent


@dataclass(frozen=True)
class Config:
    """The values are checked and brought into their standard types, so 2 and 2.0 are the same."""

    strategy: str
    params: Mapping[str, Any]
    instrument_ids: tuple[int, ...]
    start: date
    end: date
    costs: Costs
    rf: float | str
    """A yearly rate, or "UST13W" for that series."""
    seed: int | None = None
    """Kept for a strategy that draws numbers, and dropped for all others."""

    def __post_init__(self) -> None:
        if self.strategy not in STRATEGIES:
            raise ValueError(f"unknown strategy {self.strategy!r}: use one of {list(STRATEGIES)}")
        strategy = STRATEGIES[self.strategy]
        ids = sorted(
            whole_number("instrument_ids", item, minimum=0) for item in self.instrument_ids
        )
        if not ids or len(set(ids)) < len(ids):
            raise ValueError(f"instrument_ids must be different ids, at least one, got {ids}")
        start, end = pd.Timestamp(self.start).date(), pd.Timestamp(self.end).date()
        if start >= end:
            raise ValueError(f"start must be before end, got {start} and {end}")
        seed = self.seed if strategy.needs_seed else None
        if strategy.needs_seed:
            if seed is None:
                raise ValueError(f"{self.strategy} needs a seed")
            seed = whole_number("seed", seed, minimum=0)
        standard = {
            "params": MappingProxyType(strategy.check(self.params)),
            "instrument_ids": tuple(ids),
            "start": start,
            "end": end,
            "costs": Costs(_decimal(self.costs.commission_bps), _decimal(self.costs.slippage_bps)),
            "rf": _standard_rf(self.rf),
            "seed": seed,
        }
        for name, value in standard.items():
            object.__setattr__(self, name, value)

    def __reduce__(self) -> tuple[Any, ...]:
        """For other processes: the read-only `params` cannot be pickled as they are."""
        values = {item.name: getattr(self, item.name) for item in fields(self)}
        return Config, tuple((values | {"params": dict(self.params)}).values())

    @cached_property
    def json(self) -> str:
        """The standard text of spec 04, section 5: sorted keys and no spaces."""
        content: dict[str, Any] = {
            "strategy": self.strategy,
            "params": dict(self.params),
            "instrument_ids": self.instrument_ids,
            "start": self.start.isoformat(),
            "end": self.end.isoformat(),
            "costs": {
                "commission_bps": self.costs.commission_bps,
                "slippage_bps": self.costs.slippage_bps,
            },
            "rf": {"series": self.rf} if isinstance(self.rf, str) else {"annual": self.rf},
        }
        if self.seed is not None:
            content["seed"] = self.seed
        return json.dumps(content, sort_keys=True, separators=(",", ":"), allow_nan=False)

    @cached_property
    def config_hash(self) -> str:
        return sha256(self.json.encode()).hexdigest()

    @property
    def window(self) -> tuple[tuple[int, ...], date, date]:
        """Configs with the same window have returns on the same days."""
        return self.instrument_ids, self.start, self.end


def _decimal(value: float) -> float:
    return round(float(value), DECIMALS) + 0.0  # -0.0 becomes 0.0


def _standard_rf(rf: float | str) -> float | str:
    if rf is None:
        raise BacktestError("RF_REQUIRED", "a risk-free rate is required: there is no default")
    if isinstance(rf, str):
        if rf != RATE_SERIES:
            raise ValueError(f"rf must be a yearly rate or {RATE_SERIES!r}, got {rf!r}")
        return rf
    if not math.isfinite(rf):
        raise ValueError(f"rf must be a finite yearly rate, got {rf!r}")
    return _decimal(rf)


@dataclass(frozen=True)
class Grid:
    params: tuple[dict[str, Any], ...]
    """The requested set first, then the grid in the order given. Every set is there once."""
    dropped: int
    """Sets that break a condition between parameters, like fast >= slow."""


def parameter_grid(
    code: str,
    params: Mapping[str, Any],
    grid: Mapping[str, Sequence[Any]] | None = None,
    *,
    limit: int = MAX_GRID,
) -> Grid:
    """`params` and every combination of the values in `grid` (spec 05, section 4.2).

    A parameter that is not in `grid` keeps its value from `params`. A wrong name or value is an
    error, and so are more than `limit` sets in the grid.
    """
    strategy = STRATEGIES[code]
    first = strategy.check(params)
    if not grid:
        return Grid(params=(first,), dropped=0)

    values = _grid_values(strategy, grid)
    found: dict[tuple[Any, ...], dict[str, Any]] = {}
    dropped = 0
    names = [parameter.name for parameter in strategy.parameters]
    for combination in itertools.product(*(values.get(name, [first[name]]) for name in names)):
        choice = dict(zip(names, combination, strict=True))
        if not strategy.allows(choice):
            dropped += 1
            continue
        found[combination] = choice
        if len(found) > limit:
            raise BacktestError("LIMIT_EXCEEDED", f"the grid has more than {limit} sets")
    return Grid(params=tuple(({tuple(first.values()): first} | found).values()), dropped=dropped)


def _grid_values(strategy: Strategy, grid: Mapping[str, Sequence[Any]]) -> dict[str, list[Any]]:
    """The different values of each parameter. Raises one error that lists every problem."""
    known = {parameter.name: parameter for parameter in strategy.parameters}
    problems = []
    values: dict[str, list[Any]] = {}
    for name, items in grid.items():
        if name not in known:
            problems.append(f"{name!r} is not a parameter: use {', '.join(known) or 'no grid'}")
        elif isinstance(items, str) or not isinstance(items, Sequence) or not items:
            problems.append(f"{name} must be a list with at least one value, got {items!r}")
        else:
            limits = known[name].limits
            wrong = [item for item in items if not known[name].accepts(item)]
            problems += [f"{name} must be {limits}, got {item!r}" for item in wrong]
            if not wrong:
                values[name] = list(dict.fromkeys(known[name].convert(item) for item in items))
    if problems:
        raise ParameterError(f"{strategy.code}: grid: {'; '.join(problems)}")
    return values


@dataclass(frozen=True)
class Neighbours:
    configs: tuple[Config, ...]
    dropped: int
    """Different sets outside the limits of the strategy or against one of its conditions."""


def neighbours(config: Config) -> Neighbours:
    """Every set with one or two parameters moved by 10% or 20% (spec 07, section 5.2)."""
    strategy = STRATEGIES[config.strategy]
    moved = {
        parameter.name: [
            _moved(config.params[parameter.name], step, whole=parameter.kind == "integer")
            for step in STEPS
        ]
        for parameter in strategy.parameters
    }
    changes = [{name: value} for name, values in moved.items() for value in values]
    changes += [
        {first: one, second: two}
        for first, second in itertools.combinations(moved, 2)
        for one, two in itertools.product(moved[first], moved[second])
    ]
    sets = {tuple(choice.values()): choice for choice in ({**config.params, **c} for c in changes)}
    kept = []
    for choice in sets.values():
        try:
            kept.append(replace(config, params=choice))
        except ParameterError:
            continue
    return Neighbours(configs=tuple(kept), dropped=len(sets) - len(kept))


def _moved(value: int | float, step: int, *, whole: bool) -> int | float:
    if not whole:
        return round(value * (1 + step / 100), DECIMALS)
    number = int(value)
    size = max(1, (number * abs(step) + 50) // 100)  # half rounds up, in whole numbers only
    return number + size if step > 0 else number - size


def comparison_group(config: Config, family: Iterable[Config]) -> tuple[Config, ...]:
    """The configs of `family` on the window of `config`, with its costs and its rate.

    Configs that are the same after that count once, at their first place (spec 07, section 4).
    Used by walk-forward, permutation and PBO. These are not new trials.
    """
    same_window = (other for other in family if other.window == config.window)
    group = [replace(other, costs=config.costs, rf=config.rf) for other in same_window]
    return tuple({member.config_hash: member for member in group}.values())

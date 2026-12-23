"""Counting every config that was tried (spec 04, section 5; 07, section 4).

N is the number of different configs in a family plus those tried elsewhere. It never goes down.
The Sharpe ratio of a config comes from the row made with the data and the code of now, never from
the latest row: data or code can go back to an earlier state.
"""

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

from quanttouchstone import provenance
from quanttouchstone.backtest.configs import Config, neighbours
from quanttouchstone.backtest.validation import Market, evaluate, window_hash
from quanttouchstone.indicators._checks import whole_number

__all__ = [
    "MemoryLedger",
    "Plan",
    "Trial",
    "TrialLedger",
    "current_trials",
    "n_trials",
    "plan_trials",
    "record_trials",
]


@dataclass(frozen=True)
class Trial:
    config: Config
    data_hash: str
    code_version: str
    sharpe_per_period: float | None
    """None if it is not defined. The trial still counts."""
    n_obs: int

    @property
    def key(self) -> tuple[str, str, str]:
        """A family has one row for each key."""
        return self.config.config_hash, self.data_hash, self.code_version


class TrialLedger(Protocol):
    """The trials of one family. Rows are only ever added."""

    @property
    def external_trials(self) -> int:
        """Configs that the user tried outside the system."""

    def add(self, trials: Iterable[Trial]) -> None:
        """Add all rows, or none after an error. A row whose key exists is left out."""

    def find(self, config_hash: str, data_hash: str, code_version: str) -> Trial | None:
        """The row with exactly this key."""

    def configs(self) -> tuple[Config, ...]:
        """Every different config, in the order in which each was first added."""

    def examined(self) -> tuple[Config, ...]:
        """The configs of the runs whose sensitivity or audit has succeeded."""


class MemoryLedger:
    """For tests, the demo and a command without a family. It is gone when the process ends."""

    def __init__(self, external_trials: int = 0) -> None:
        self._external_trials = whole_number("external_trials", external_trials, minimum=0)
        self._rows: dict[tuple[str, str, str], Trial] = {}
        self._examined: dict[str, Config] = {}

    @property
    def external_trials(self) -> int:
        return self._external_trials

    @property
    def rows(self) -> tuple[Trial, ...]:
        """Every row, oldest first."""
        return tuple(self._rows.values())

    def add(self, trials: Iterable[Trial]) -> None:
        for trial in tuple(trials):
            self._rows.setdefault(trial.key, trial)

    def find(self, config_hash: str, data_hash: str, code_version: str) -> Trial | None:
        return self._rows.get((config_hash, data_hash, code_version))

    def configs(self) -> tuple[Config, ...]:
        return _different(trial.config for trial in self._rows.values())

    def examined(self) -> tuple[Config, ...]:
        return tuple(self._examined.values())

    def mark_examined(self, config: Config) -> None:
        """Call this after a sensitivity or an audit of the run of `config` has succeeded."""
        self._examined.setdefault(config.config_hash, config)


@dataclass(frozen=True)
class Plan:
    """What a request would add to a family. Making a plan changes nothing."""

    requested: tuple[Config, ...]
    """The different configs of the request."""
    from_sensitivity: tuple[Config, ...]
    """New neighbours that count because the request switches to one of them."""
    n_now: int
    to_add: int
    """How much N grows, `from_sensitivity` included."""


def n_trials(ledger: TrialLedger) -> int:
    """N of spec 07, section 4. The only place with this formula."""
    return len(ledger.configs()) + ledger.external_trials


def plan_trials(ledger: TrialLedger, requested: Sequence[Config]) -> Plan:
    """Which configs count if `requested` is run.

    Running a neighbour that a sensitivity has shown means that all its neighbours were looked at,
    so they all count. A strategy with parameters that the family already has is no switch: a new
    period, cost or rate then counts for that config alone.
    """
    known = ledger.configs()
    hashes = {config.config_hash for config in known}
    tried = {_choice(config) for config in known}
    wanted = _different(requested)
    new_choices = {_choice(config) for config in wanted} - tried

    switched: list[Config] = []
    for run in ledger.examined() if new_choices else ():
        around = neighbours(run).configs
        if any(_choice(config) in new_choices for config in around):
            switched += around

    skip = hashes | {config.config_hash for config in wanted}
    extra = tuple(item for item in _different(switched) if item.config_hash not in skip)
    new = [config for config in wanted if config.config_hash not in hashes]
    return Plan(
        requested=wanted,
        from_sensitivity=extra,
        n_now=n_trials(ledger),
        to_add=len(new) + len(extra),
    )


def record_trials(ledger: TrialLedger, requested: Sequence[Config], market: Market) -> Plan:
    """Compute and count `requested`, and the neighbours of `plan_trials`. Returns that plan."""
    plan = plan_trials(ledger, requested)
    markets = {market.instrument_id: market}
    _record(ledger, plan.requested + plan.from_sensitivity, markets)
    return plan


def current_trials(ledger: TrialLedger, markets: Mapping[int, Market]) -> tuple[Trial, ...]:
    """One row for each config of the family, all made with the data and the code of now.

    A config without such a row is computed and its row added. N stays the same.
    """
    return _record(ledger, ledger.configs(), markets)


def _record(
    ledger: TrialLedger, configs: Iterable[Config], markets: Mapping[int, Market]
) -> tuple[Trial, ...]:
    """The matching row of each config. All are computed before the first one is added."""
    version = provenance.CODE_VERSION
    rows = []
    for config in configs:
        (instrument_id,) = config.instrument_ids
        market = markets[instrument_id]
        data = window_hash(config, market)
        row = ledger.find(config.config_hash, data, version)
        if row is None:
            result = evaluate(config, market)
            row = Trial(config, data, version, result.sharpe_per_period, result.n_obs)
        rows.append(row)
    ledger.add(rows)
    return tuple(rows)


def _different(configs: Iterable[Config]) -> tuple[Config, ...]:
    """Each config once, at its first place."""
    unique: dict[str, Config] = {}
    for config in configs:
        unique.setdefault(config.config_hash, config)
    return tuple(unique.values())


def _choice(config: Config) -> tuple[Any, ...]:
    """What the user chose, without the period, the costs, the rate and the seed."""
    return config.strategy, config.instrument_ids, tuple(config.params.items())

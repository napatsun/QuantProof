"""One audit: every gate, the verdict and what is needed to repeat it (spec 05, section 6; 07).

The defaults are those of `local`. The API passes the smaller limits of `hosted` (spec 02,
section 6): 2,000 rounds, 10 blocks and `cuts="sample"`.
"""

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import date
from types import MappingProxyType
from typing import Any, Literal

import pandas as pd

from quanttouchstone import provenance
from quanttouchstone.audit.deflated_sharpe import family_deflated_sharpe
from quanttouchstone.audit.gates import (
    THRESHOLDS,
    Gate,
    Verdict,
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
from quanttouchstone.audit.look_ahead import Cuts, look_ahead
from quanttouchstone.audit.overfitting import group_overfitting
from quanttouchstone.backtest import BPS
from quanttouchstone.backtest.configs import Config, comparison_group
from quanttouchstone.backtest.trials import (
    MemoryLedger,
    TrialLedger,
    current_trials,
    record_trials,
)
from quanttouchstone.backtest.validation import (
    Market,
    _first_best,
    _signals,
    _window,
    evaluate,
    sensitivity,
    walk_forward,
)
from quanttouchstone.indicators._checks import whole_number
from quanttouchstone.montecarlo.permutation import permutation
from quanttouchstone.montecarlo.stress import cost_stress

__all__ = ["WARNINGS", "AuditWarning", "DividendGap", "Report", "audit", "audit_best"]

ENTRIES_ADVISED = 10

type WarningCode = Literal[
    "DIVIDEND_GAP", "FEW_ENTRIES", "TRIALS_OUTSIDE_WINDOW", "EXTERNAL_TRIALS_WITHOUT_SHARPE"
]

# Every warning and the names of its arguments. A test compares them with the texts.
WARNINGS: Mapping[WarningCode, frozenset[str]] = MappingProxyType(
    {
        "DIVIDEND_GAP": frozenset({"symbol", "start", "end", "missing"}),
        "FEW_ENTRIES": frozenset({"entries", "entries_advised"}),
        "TRIALS_OUTSIDE_WINDOW": frozenset({"trials"}),
        "EXTERNAL_TRIALS_WITHOUT_SHARPE": frozenset({"trials"}),
    }
)


@dataclass(frozen=True)
class DividendGap:
    """A period that may lack dividends (spec 03, section 3.5). The caller finds these."""

    symbol: str
    start: date
    end: date
    missing: int
    """Number of dividends that may be missing."""


@dataclass(frozen=True)
class AuditWarning:
    """It never changes the verdict."""

    code: WarningCode
    args: dict[str, int | str]


@dataclass(frozen=True)
class Report:
    verdict: Verdict
    gates: tuple[Gate, ...]
    warnings: tuple[AuditWarning, ...]
    n_trials: int
    """N, with the trials outside the system."""
    config: dict[str, Any]
    """The thresholds, and how much was computed."""
    seed: int
    code_version: str
    data_hash: str
    """Of the data of every config in the family."""

    def as_dict(self) -> dict[str, Any]:
        """For JSON. It has summary numbers only: no prices and no daily series."""
        return asdict(self)


def audit(
    config: Config,
    ledger: TrialLedger,
    markets: Mapping[int, Market],
    *,
    seed: int = 42,
    rounds: int = 10_000,
    blocks: int = 16,
    cuts: Cuts = "all",
    dividend_gaps: Iterable[DividendGap] = (),
) -> Report:
    """Audit the run of `config`, which must be in the family of `ledger`.

    `markets` has every instrument of the family. Every gate is computed, also after one that
    fails. N stays the same: at most the rows for the data and the code of now are added.

    A caller with a `MemoryLedger` calls its `mark_examined` afterwards, because the report shows
    how the neighbours do.
    """
    rounds = whole_number("rounds", rounds, minimum=1)
    seed = whole_number("seed", seed, minimum=0)
    deflated = family_deflated_sharpe(config, ledger, markets)  # raises if not in the family
    (instrument_id,) = config.instrument_ids
    market = markets[instrument_id]
    family = ledger.configs()
    run = evaluate(config, market)
    prices, warm_up_days = _window(config, market)

    future = look_ahead(
        lambda known: _signals(config, known),
        prices,
        warm_up_days=warm_up_days,
        cuts=cuts,
        seed=seed,
    )
    shifted = permutation(config, family, market, seed=seed, rounds=rounds)
    # The gate reads the doubled cost and the break-even. Neither depends on the random rounds.
    stressed = cost_stress(config, market, seed=seed, rounds=1)
    gates = (
        data_gate(run),
        look_ahead_gate(future),
        dsr_gate(deflated),
        pbo_gate(group_overfitting(config, family, market, blocks=blocks)),
        permutation_gate(shifted),
        walk_forward_gate(walk_forward(comparison_group(config, family), market)),
        cost_stress_gate(stressed, cost_bps=2 * config.costs.per_side * BPS),
        sensitivity_gate(sensitivity(config, market)),
    )
    hashes = [
        (trial.config.config_hash, trial.data_hash) for trial in current_trials(ledger, markets)
    ]
    return Report(
        verdict=verdict(gates),
        gates=gates,
        warnings=(
            *_gap_warnings(dividend_gaps, market.symbol, prices.index),
            *_trial_warnings(config, family, ledger.external_trials, len(run.backtest.trades)),
        ),
        n_trials=deflated.n_trials,
        config={
            "thresholds": {
                gate: dict(limit) if isinstance(limit, dict) else limit
                for gate, limit in THRESHOLDS.items()
            },
            "rounds": rounds,
            "permutation_rounds": shifted.rounds,
            "pbo_blocks": blocks,
            "g2_cuts": cuts,
            "g2_days_checked": future.checked,
            "g2_days_total": future.total,
        },
        seed=seed,
        code_version=provenance.CODE_VERSION,
        data_hash=provenance.family_hash(hashes),
    )


def audit_best(
    group: Sequence[Config],
    market: Market,
    *,
    seed: int = 42,
    rounds: int = 10_000,
    blocks: int = 16,
    cuts: Cuts = "all",
) -> Report:
    """Try every config of `group` on one market and audit the one with the best Sharpe ratio.

    N is the size of the group. The trials are counted in memory only. Equal Sharpe ratios go to
    the config that comes first, and so does a group without any Sharpe ratio.
    """
    if not group:
        raise ValueError("group must have at least one config")
    ledger = MemoryLedger()
    record_trials(ledger, group, market)
    best = _first_best([row.sharpe_per_period for row in ledger.rows]) or 0
    return audit(
        ledger.rows[best].config,
        ledger,
        {market.instrument_id: market},
        seed=seed,
        rounds=rounds,
        blocks=blocks,
        cuts=cuts,
    )


def _gap_warnings(
    gaps: Iterable[DividendGap], symbol: str, days: pd.DatetimeIndex
) -> list[AuditWarning]:
    """One for each gap that overlaps the data of the run, warm-up included."""
    first, last = days[0].date(), days[-1].date()
    return [
        AuditWarning(
            "DIVIDEND_GAP",
            {
                "symbol": gap.symbol,
                "start": gap.start.isoformat(),
                "end": gap.end.isoformat(),
                "missing": gap.missing,
            },
        )
        for gap in gaps
        if gap.symbol == symbol and gap.start <= last and gap.end >= first
    ]


def _trial_warnings(
    config: Config, family: Iterable[Config], external: int, entries: int
) -> list[AuditWarning]:
    outside = sum(
        other.instrument_ids == config.instrument_ids and other.window != config.window
        for other in family
    )
    found = []
    if entries < ENTRIES_ADVISED:
        found.append(
            AuditWarning("FEW_ENTRIES", {"entries": entries, "entries_advised": ENTRIES_ADVISED})
        )
    if outside:
        found.append(AuditWarning("TRIALS_OUTSIDE_WINDOW", {"trials": outside}))
    if external:
        found.append(AuditWarning("EXTERNAL_TRIALS_WITHOUT_SHARPE", {"trials": external}))
    return found

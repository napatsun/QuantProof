"""The work of a backtest job. It only reads: the worker writes what comes back."""

from collections.abc import Iterable, Mapping
from dataclasses import asdict
from typing import Any
from uuid import UUID

import numpy as np
import pandas as pd
from quanttouchstone import provenance
from quanttouchstone.backtest.configs import MAX_GRID, RATE_SERIES, Config, parameter_grid
from quanttouchstone.backtest.trials import Trial, TrialLedger, record_trials
from quanttouchstone.backtest.validation import Evaluation, evaluate, window_hash

from app.db import research
from app.db.market import read_market
from app.db.read import Reader
from app.db.trials import config_from_json
from app.services.requests import used_sources, with_grid
from app.worker import Result, Tick

MAX_POINTS = 600


class Watched:
    """A ledger to read from, which keeps what is added, and calls `tick` before each config."""

    def __init__(self, ledger: TrialLedger, tick: Tick, total: int) -> None:
        self._ledger = ledger
        self._tick = tick
        self._total = total
        self._done = 0
        self.added: tuple[Trial, ...] = ()

    @property
    def external_trials(self) -> int:
        return self._ledger.external_trials

    def configs(self) -> tuple[Config, ...]:
        return self._ledger.configs()

    def examined(self) -> tuple[Config, ...]:
        return self._ledger.examined()

    def find(self, config_hash: str, data_hash: str, code_version: str) -> Trial | None:
        self._tick(self._done / self._total)
        self._done += 1
        return self._ledger.find(config_hash, data_hash, code_version)

    def add(self, trials: Iterable[Trial]) -> None:
        self.added = tuple(trials)


def calculate(reader: Reader, request: Mapping[str, Any], tick: Tick) -> Result:
    family = research.family(reader, UUID(request["family_id"]))
    if family is None:
        raise LookupError("the family is gone")
    market = read_market(reader, request["instrument_id"])
    base = config_from_json({**request, "instrument_ids": [market.instrument_id]})
    grid = parameter_grid(base.strategy, base.params, request["grid"], limit=MAX_GRID)
    configs = with_grid(base, grid)
    ledger = Watched(research.ledger(reader, family), tick, len(configs))
    record_trials(ledger, configs, market)

    main = configs[0]
    result = evaluate(main, market)
    # The line to compare with. It is not a choice of the user, so it is no trial.
    holding = evaluate(
        Config("buy_hold", {}, main.instrument_ids, main.start, main.end, main.costs, main.rf),
        market,
    )
    sharpes = {trial.config.config_hash: trial.sharpe_per_period for trial in ledger.added}
    scale = market.periods_per_year**0.5
    summary = {
        **_metrics(result),
        "configs": [
            {
                "params": dict(config.params),
                "sharpe": None
                if (sharpe := sharpes[config.config_hash]) is None
                else sharpe * scale,
            }
            for config in configs
        ],
    }
    first = market.prices.index[
        max(0, market.prices.index.searchsorted(pd.Timestamp(main.start)) - result.warm_up_days)
    ]
    return Result(
        run={
            "family_id": family.id,
            "strategy": main.strategy,
            "instrument_ids": list(main.instrument_ids),
            "params": dict(main.params),
            "config": {name: request[name] for name in ("start", "end", "costs", "rf")},
            "seed": request["seed"],
            "code_version": provenance.CODE_VERSION,
            "data_hash": window_hash(main, market),
            "metrics": {**summary, "data_from": first.date().isoformat()},
            "equity": _equity(result, holding),
            "sources": list(
                used_sources(
                    reader,
                    market.instrument_id,
                    first.date(),
                    main.end,
                    with_series=main.rf == RATE_SERIES,
                )
            ),
        },
        trials=ledger.added,
    )


def _metrics(result: Evaluation) -> dict[str, Any]:
    """Only values about the whole period: `qts purge` keeps them (spec 04, sections 5 and 7)."""
    backtest = result.backtest
    return {
        **asdict(backtest.metrics),
        "total_return": float(backtest.equity.iloc[-1] - 1),
        "entries": len(backtest.trades),
        "held_share": float(backtest.weights.iloc[1:].mean()),
        "n_obs": result.n_obs,
        "warm_up_days": result.warm_up_days,
    }


def _equity(result: Evaluation, holding: Evaluation) -> dict[str, Any]:
    """Every daily series is here and nowhere else, because this is what `qts purge` empties."""
    line, other = result.backtest.equity, holding.backtest.equity
    count = min(len(line), MAX_POINTS)
    places = np.linspace(0, len(line) - 1, count).round().astype(int)  # with the first and last
    return {
        "dates": [day.date().isoformat() for day in line.index[places]],
        "strategy": [float(value) for value in line.iloc[places]],
        "buy_hold": [float(value) for value in other.iloc[places]],
    }

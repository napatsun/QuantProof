"""The work of a backtest job. It only reads: the worker writes what comes back."""

import itertools
import sys
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict
from datetime import date
from typing import Any
from uuid import UUID

import numpy as np
from quanttouchstone import provenance
from quanttouchstone.backtest.configs import RATE_SERIES, Config, neighbours, parameter_grid
from quanttouchstone.backtest.trials import MemoryLedger, Trial, TrialLedger, record_trials
from quanttouchstone.backtest.validation import Evaluation, Market, evaluate, window_hash

from app.db import research
from app.db.jobs import RunResult
from app.db.market import read_market
from app.db.read import Reader
from app.db.trials import config_from_json
from app.services.inputs import Snapshot, first_day, need_data, used_sources
from app.services.requests import with_grid
from app.worker import Tick, Work

MAX_POINTS = 600


def load_backtest(reader: Reader, request: Mapping[str, Any]) -> Work:
    """Without a family, which is only possible in `qts`, the trials are in memory."""
    stored: TrialLedger = MemoryLedger()
    family_id = None
    if request["family_id"] is not None:
        family = research.family(reader, UUID(request["family_id"]))
        if family is None:
            raise LookupError("the family is gone")
        family_id, stored = family.id, research.ledger(reader, family)
    market = read_market(reader, request["instrument_id"])
    base = config_from_json({**request, "instrument_ids": [market.instrument_id]})
    grid = parameter_grid(base.strategy, base.params, request["grid"], limit=sys.maxsize)
    configs = with_grid(base, grid)
    counted = _neighbours(reader, request.get("counted_runs", ()), stored)
    need_data((*configs, *counted), {market.instrument_id: market})
    main = configs[0]
    first = first_day(main, market)
    sources = used_sources(
        reader, market.instrument_id, first, main.end, with_series=main.rf == RATE_SERIES
    )

    def work(tick: Tick) -> RunResult:
        done = itertools.count()
        total = len(configs) + len(counted)
        ledger = Snapshot(stored, lambda: tick(next(done) / total))
        record_trials(ledger, (*configs, *counted), market)
        trials = tuple(ledger.rows.values())
        return RunResult(
            run={
                "family_id": family_id,
                "strategy": main.strategy,
                "instrument_ids": list(main.instrument_ids),
                "params": dict(main.params),
                "config": {name: request[name] for name in ("start", "end", "costs", "rf")},
                "seed": request["seed"],
                "code_version": provenance.CODE_VERSION,
                "data_hash": window_hash(main, market),
                **_results(configs, market, trials, first),
                "sources": list(sources),
            },
            trials=trials,
        )

    return work


def _results(
    configs: Sequence[Config], market: Market, trials: Iterable[Trial], first: date
) -> dict[str, Any]:
    """`metrics` and `equity`."""
    main = configs[0]
    result = evaluate(main, market)
    # The line to compare with. It is not a choice of the user, so it is no trial.
    holding = evaluate(
        Config("buy_hold", {}, main.instrument_ids, main.start, main.end, main.costs, main.rf),
        market,
    )
    sharpes = {trial.config.config_hash: trial.sharpe_per_period for trial in trials}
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
    return {
        "metrics": {**summary, "data_from": first.isoformat()},
        "equity": _equity(result, holding),
    }


def _neighbours(reader: Reader, run_ids: Iterable[str], ledger: TrialLedger) -> tuple[Config, ...]:
    """The neighbours that the preview said it would count. The audits of now are not asked again:
    one that ended while this job waited was not on the page when the user pressed the button."""
    known = {config.config_hash for config in ledger.configs()}
    found: dict[str, Config] = {}
    for run_id in run_ids:
        run = research.run(reader, UUID(run_id))
        if run is None:
            raise LookupError("a run is gone")
        for config in neighbours(run.whole_config).configs:
            if config.config_hash not in known:
                found.setdefault(config.config_hash, config)
    return tuple(found.values())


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

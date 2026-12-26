"""The trials of a family in the database (spec 04, section 5; 07, section 4).

Only storage is here. The hashes, N and the choice of the matching row stay in `quanttouchstone`.
"""

import json
from collections.abc import Iterable, Mapping
from datetime import date
from typing import Any
from uuid import UUID

from quanttouchstone.backtest import Costs
from quanttouchstone.backtest.configs import Config
from quanttouchstone.backtest.trials import Trial
from sqlalchemy import Connection, text

from app.db.write import insert

__all__ = ["DatabaseLedger", "config_from_json", "trial_from_row", "trial_row"]


def config_from_json(content: Mapping[str, Any]) -> Config:
    """The config of a `trials.config`. JSONB changes the order of the keys, not the values."""
    rf = content["rf"]
    return Config(
        strategy=content["strategy"],
        params=content["params"],
        instrument_ids=tuple(content["instrument_ids"]),
        start=date.fromisoformat(content["start"]),
        end=date.fromisoformat(content["end"]),
        costs=Costs(**content["costs"]),
        rf=rf["series"] if "series" in rf else rf["annual"],
        seed=content.get("seed"),
    )


def trial_row(trial: Trial) -> dict[str, Any]:
    """The columns of `trials` that say what was tried. The demo keeps the same in its jobs."""
    return {
        "config": json.loads(trial.config.json),
        "config_hash": trial.config.config_hash,
        "data_hash": trial.data_hash,
        "code_version": trial.code_version,
        "sharpe_per_period": trial.sharpe_per_period,
        "n_obs": trial.n_obs,
    }


def trial_from_row(row: Mapping[str, Any]) -> Trial:
    config = _stored_config(row["config"], row["config_hash"])
    return Trial(
        config, row["data_hash"], row["code_version"], row["sharpe_per_period"], row["n_obs"]
    )


class DatabaseLedger:
    """A `TrialLedger`. The caller owns the transaction of `connection`."""

    def __init__(self, connection: Connection, family_id: UUID, run_id: UUID | None = None) -> None:
        """`run_id` is the run that new rows belong to. Without one, the ledger is read-only."""
        self._connection = connection
        self._family_id = family_id
        self._run_id = run_id
        self.external_trials  # noqa: B018 - raises now if there is no such family

    @property
    def external_trials(self) -> int:
        count = self._connection.execute(
            text("SELECT external_trials FROM strategy_families WHERE id = :family"),
            {"family": self._family_id},
        ).scalar_one_or_none()
        if count is None:
            raise LookupError(f"there is no family {self._family_id}")
        return int(count)

    def add(self, trials: Iterable[Trial]) -> None:
        trials = tuple(trials)
        if not trials:
            return
        if self._run_id is None:
            raise ValueError("a run_id is required to add trials")
        with self._connection.begin_nested():
            insert(
                self._connection,
                "trials",
                [
                    {"family_id": self._family_id, "run_id": self._run_id, **trial_row(trial)}
                    for trial in trials
                ],
            )

    def find(self, config_hash: str, data_hash: str, code_version: str) -> Trial | None:
        row = self._connection.execute(
            text(
                "SELECT config, sharpe_per_period, n_obs FROM trials WHERE family_id = :family "
                "AND config_hash = :config AND data_hash = :data AND code_version = :code"
            ),
            {
                "family": self._family_id,
                "config": config_hash,
                "data": data_hash,
                "code": code_version,
            },
        ).one_or_none()
        if row is None:
            return None
        config = _stored_config(row.config, config_hash)
        return Trial(config, data_hash, code_version, row.sharpe_per_period, row.n_obs)

    def configs(self) -> tuple[Config, ...]:
        rows = self._connection.execute(
            text(
                "SELECT config, config_hash FROM (SELECT DISTINCT ON (config_hash) * FROM trials "
                "WHERE family_id = :family ORDER BY config_hash, id) first ORDER BY id"
            ),
            {"family": self._family_id},
        )
        return tuple(_stored_config(row.config, row.config_hash) for row in rows)

    def examined(self) -> tuple[Config, ...]:
        """From the jobs of the owner and the audit reports (spec 04, section 5)."""
        rows = self._connection.execute(
            text(
                """
                SELECT r.strategy, r.params, r.instrument_ids, r.config, r.seed
                FROM backtest_runs r JOIN (
                    SELECT request->>'run_id' AS run_id, finished_at AS at FROM jobs
                    WHERE kind = 'sensitivity' AND scope = 'owner' AND status = 'succeeded'
                    UNION ALL SELECT run_id::text, created_at FROM audit_reports
                ) e ON e.run_id = r.id::text
                WHERE r.family_id = :family GROUP BY r.id ORDER BY min(e.at), r.id
                """
            ),
            {"family": self._family_id},
        )
        found: dict[str, Config] = {}
        for row in rows:
            config = config_from_json(
                {
                    **row.config,
                    "strategy": row.strategy,
                    "params": row.params,
                    "instrument_ids": row.instrument_ids,
                    "seed": row.seed,
                }
            )
            found.setdefault(config.config_hash, config)
        return tuple(found.values())


def _stored_config(content: Mapping[str, Any], config_hash: str) -> Config:
    config = config_from_json(content)
    if config.config_hash != config_hash:
        raise RuntimeError(f"a stored config no longer has its config_hash {config_hash}")
    return config

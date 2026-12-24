"""Every text of Trade Check as a key with arguments. The texts are in apps/web/messages."""

from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType

type Argument = float | str

# Every key and the names of its arguments. A test compares them with the texts. A reason has three
# texts: what happened, what it means and what is needed. `unit` is `trades`, `closing_days` (days
# on which a trade closed) or `days` (days of an account value).
REASONS: Mapping[str, frozenset[str]] = MappingProxyType(
    {
        f"tradecheck.reasons.{key}": frozenset(names.split())
        for key, names in {
            "too_few": "unit count required",
            "too_few_wins": "unit count required",
            "too_few_losses": "unit count required",
            "no_dsr": "unit",
            "interval": "unit low high",
            "dsr": "unit sharpe expected_best dsr dsr_required n_tried",
            "evidence": "unit low high dsr dsr_required n_tried",
        }.items()
    }
)
ANSWERS: Mapping[str, frozenset[str]] = MappingProxyType(
    {
        f"tradecheck.answers.{key}": frozenset(names.split())
        for key, names in {
            "concentration.spread": "unit removed",
            "concentration.concentrated": "unit removed",
            "concentration.no_profit": "unit",
            "costs.break_even": "break_even_bps extra_cost_bps",
            "costs.no_profit": "extra_cost_bps",
            "costs.not_enough_data": "",
            "drawdown.measured": "drawdown",
            "drawdown.simulated": "drawdown drawdown_95 level probability",
        }.items()
    }
)
LIMITATIONS: Mapping[str, frozenset[str]] = MappingProxyType(
    {
        f"tradecheck.limitations.{key}": frozenset(names.split())
        for key, names in {
            "no_risk_free_rate": "",
            "dsr_is_estimate": "",
            "depends_on_n_tried": "n_tried",
            "history_not_verified": "",
            "overlapping_trades": "",
        }.items()
    }
)
NOTES: Mapping[str, frozenset[str]] = MappingProxyType(
    {"tradecheck.notes.daily_results": frozenset({"trades", "days"})}
)
MESSAGES: Mapping[str, frozenset[str]] = MappingProxyType(
    {**REASONS, **ANSWERS, **LIMITATIONS, **NOTES}
)


@dataclass(frozen=True)
class Message:
    key: str
    args: dict[str, Argument] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if set(self.args) != MESSAGES[self.key]:
            raise ValueError(f"{self.key} needs {sorted(MESSAGES[self.key])}")

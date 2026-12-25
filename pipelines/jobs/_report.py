"""What a job with data of Alpaca says (spec 10, section 6).

The normal output has counts for each code, the status and the days of the run. Which symbol and
which day a code is about can say something about the prices, so it is only shown with `--details`.
"""

from collections.abc import Callable
from dataclasses import dataclass, field

from pipelines.jobs._runs import Run

WARNING = (
    "DETAILS FOR THE OWNER ONLY: they come from data of Alpaca. "
    "Do not send them to an AI and do not publish them."
)


@dataclass
class Report:
    run: Run
    codes: dict[str, list[str]] = field(default_factory=dict)
    """For each code what it is about, with symbols and days. Never a price."""
    facts: list[str] = field(default_factory=list)
    """Lines without a symbol."""

    def add(self, code: str, about: str) -> None:
        self.codes.setdefault(code, []).append(about)

    def count(self, code: str) -> int:
        return len(self.codes.get(code, []))

    def counts(self) -> str:
        return ", ".join(f"{code} {len(found)}" for code, found in sorted(self.codes.items()))

    def show(self, say: Callable[[str], None], details: bool) -> None:
        for line in self.facts:
            say(f"  {line}")
        for code, found in sorted(self.codes.items()):
            say(f"  {code}: {len(found):,}")
        if details:
            say(WARNING)
            for code, found in sorted(self.codes.items()):
                say(f"  {code}: {'; '.join(found)}")

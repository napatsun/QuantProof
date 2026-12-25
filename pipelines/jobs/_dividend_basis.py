"""Does the source write a dividend from before a split as it was paid, or adjusted?

The documentation does not say it, so the prices are asked (spec 06, section 3). `close` is after
splits. On an ex-date the gap between `close` and `adj_close` grows by the dividend for one share
of today. The amount of the event is either the same (adjusted), or that times the later splits
(as paid).
"""

import math
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass

from pipelines.jobs._ratios import ADJUSTED, AS_PAID

NEAR = 0.25
CLEAR_RATIO = 2.0  # both answers are too similar for a smaller split
ROUNDING = 0.005  # half a cent, in case the source rounds its prices to cents
SIGNAL = 4.0  # the smaller answer must be this many times the possible error
FEWEST = 10
SHARE_OF_DECIDED, SHARE_OF_TESTED = 0.95, 0.5


@dataclass(frozen=True)
class ExDate:
    """A dividend with a split after it, and the prices of its day and of the day before."""

    amount: float
    ratio: float
    """All later splits multiplied."""
    close_before: float
    adjusted_before: float
    close: float
    adjusted: float


@dataclass(frozen=True)
class Basis:
    as_paid: int
    adjusted: int
    neither: int
    too_small: int

    @property
    def answer(self) -> str | None:
        """None if it is not clear."""
        decided = self.as_paid + self.adjusted
        winner = max(self.as_paid, self.adjusted)
        tested = decided + self.neither
        if decided < FEWEST or winner < SHARE_OF_DECIDED * decided:
            return None
        if winner <= SHARE_OF_TESTED * tested:
            return None
        return AS_PAID if winner == self.as_paid else ADJUSTED

    def lines(self) -> list[str]:
        return [
            f"dividends before a split: {self.as_paid:,} as paid, {self.adjusted:,} adjusted, "
            f"{self.neither:,} like neither, {self.too_small:,} too small to tell",
            f"the source writes them: {self.answer or 'NOT CLEAR'}",
        ]


def find_basis(ex_dates: Iterable[ExDate]) -> Basis:
    found = Counter(map(_kind, ex_dates))
    return Basis(found[AS_PAID], found[ADJUSTED], found["neither"], found["small"])


def _kind(day: ExDate) -> str:
    seen = 1 - (day.adjusted_before / day.close_before) / (day.adjusted / day.close)
    if_adjusted = day.amount / day.close_before
    if_paid = if_adjusted / day.ratio
    prices = (day.close_before, day.adjusted_before, day.close, day.adjusted)
    error = ROUNDING * math.fsum(1 / price for price in prices)
    large = max(day.ratio, 1 / day.ratio) >= CLEAR_RATIO
    if not large or min(if_adjusted, if_paid) < SIGNAL * error:
        return "small"
    if abs(seen / if_paid - 1) <= NEAR:
        return AS_PAID
    if abs(seen / if_adjusted - 1) <= NEAR:
        return ADJUSTED
    return "neither"

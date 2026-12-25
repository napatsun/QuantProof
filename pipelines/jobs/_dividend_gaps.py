"""Dividends that the source may have left out (spec 03, section 3.5)."""

import math
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date
from itertools import pairwise
from statistics import median

FEWEST_DAYS = 4
TOO_LONG, STOPPED = 1.7, 3.0  # chosen by the project
INTERVALS = 8


@dataclass(frozen=True)
class Gap:
    start: date
    end: date
    missing: int


def find_gaps(ex_dates: Sequence[date], first: date, last: date) -> list[Gap]:
    """`first` and `last` are the days of the first and the last price."""
    days = sorted(set(ex_dates))
    if len(days) < FEWEST_DAYS:
        return []
    lengths = [(after - before).days for before, after in pairwise(days)]
    gaps = []
    for number, (start, end) in enumerate(pairwise(days)):
        usual = _usual(lengths[:number], lengths)
        if lengths[number] > TOO_LONG * usual:
            gaps.append(Gap(start, end, _missing(lengths[number], usual)))
    for start, end, usual in (
        (first, days[0], _usual([], lengths)),
        (days[-1], last, _usual(lengths, lengths)),
    ):
        length = (end - start).days
        if TOO_LONG * usual < length <= STOPPED * usual:  # longer: it did not pay then
            gaps.append(Gap(start, end, _missing(length, usual)))
    return sorted(gaps, key=lambda gap: gap.start)


def _usual(before: list[int], every: list[int]) -> float:
    """The median of the newest intervals before, or of all if there are fewer than 3.

    An even number of them: with 60 and 120 days in turn, the median of an odd number is one of
    the two, and the other one would look like a gap.
    """
    chosen = before[-INTERVALS:]
    if len(chosen) < 3:
        chosen = every
        if len(chosen) == 3:
            return median(chosen)
    return median(chosen[len(chosen) % 2 :])


def _missing(length: int, usual: float) -> int:
    return max(1, math.floor(length / usual + 0.5) - 1)

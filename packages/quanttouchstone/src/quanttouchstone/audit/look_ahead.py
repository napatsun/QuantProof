"""Does a signal use prices from the future? (spec 07, section 9.5)

The prices after a day are cut off and the signals are computed again. Every signal up to and
including that day must stay the same. This works for any function, so also for a strategy that is
not in the registry.
"""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

import numpy as np
import numpy.typing as npt
import pandas as pd

from quanttouchstone.audit._random import stream
from quanttouchstone.indicators._checks import Floats, whole_number

__all__ = ["Cuts", "LookAhead", "Signals", "look_ahead"]

SAMPLE = 20  # days of each kind for `sample`

type Cuts = Literal["all", "sample"]
type Signals = Callable[[pd.DataFrame], pd.Series]


@dataclass(frozen=True)
class LookAhead:
    changed: int
    """Checked days where cutting off the later prices changes a signal. 0 is a pass."""
    first_cut: pd.Timestamp | None
    """The first of them."""
    first_signal: pd.Timestamp | None
    """The first day whose signal changes with that cut. It may be before the cut."""
    checked: int
    total: int
    """Every day from the end of the warm-up to the last day but one."""
    cuts: Cuts


def look_ahead(
    signals: Signals,
    prices: pd.DataFrame,
    *,
    warm_up_days: int = 0,
    cuts: Cuts = "all",
    seed: int = 42,
) -> LookAhead:
    """Compare the signals of all `prices` with those of the prices up to each checked day.

    `all` checks every day. `sample` checks 20 random days and up to 20 others on which the signal
    changes, so it can miss a strategy that cheats on a few days only.
    """
    warm_up_days = whole_number("warm_up_days", warm_up_days, minimum=0)
    seed = whole_number("seed", seed, minimum=0)
    if cuts not in ("all", "sample"):
        raise ValueError(f"cuts must be all or sample, got {cuts!r}")
    if len(prices) < warm_up_days + 2:
        raise ValueError("prices must have at least 2 days after the warm-up")

    days = prices.index
    full = _values(signals, prices)
    every = np.arange(warm_up_days, len(days) - 1)
    chosen = every if cuts == "all" else _sample(full, every, seed)
    changed = 0
    first_cut = first_signal = None
    for cut in chosen:
        size = int(cut) + 1
        different = np.flatnonzero(~_same(_values(signals, prices.iloc[:size]), full[:size]))
        if different.size:
            changed += 1
            if first_cut is None:
                first_cut, first_signal = days[cut], days[different[0]]
    return LookAhead(
        changed=changed,
        first_cut=first_cut,
        first_signal=first_signal,
        checked=len(chosen),
        total=len(every),
        cuts=cuts,
    )


def _values(signals: Signals, prices: pd.DataFrame) -> Floats:
    result = signals(prices)
    if not (isinstance(result, pd.Series) and result.index.equals(prices.index)):
        raise ValueError("signals must return a pandas Series with the same days as prices")
    values: Floats = result.to_numpy(dtype=np.float64, na_value=np.nan)
    return values


def _same(first: Floats, second: Floats) -> npt.NDArray[np.bool_]:
    """Exactly equal, or both empty."""
    same: npt.NDArray[np.bool_] = (first == second) | (np.isnan(first) & np.isnan(second))
    return same


def _sample(full: Floats, every: npt.NDArray[np.int64], seed: int) -> npt.NDArray[np.int64]:
    random = stream(seed, "look_ahead")
    drawn = random.choice(every, size=min(SAMPLE, len(every)), replace=False)
    inner = every[every > 0]
    changes = np.setdiff1d(inner[~_same(full[inner], full[inner - 1])], drawn)
    others = random.choice(changes, size=min(SAMPLE, len(changes)), replace=False)
    return np.sort(np.concatenate((drawn, others)))

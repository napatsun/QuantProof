"""Stationary block bootstrap (spec 07, section 6.1)."""

import math
import warnings
from collections.abc import Iterator

import numpy as np
import numpy.typing as npt

from quanttouchstone.indicators._checks import Floats, whole_number
from quanttouchstone.montecarlo._random import stream

# Rounds drawn at a time, to limit memory. Changing it changes the result of every seed.
CHUNK = 250


def mean_block_length(values: Floats) -> float:
    """Politis-White block length, kept between 5 and max(5, T // 10).

    Falls back to round(T ** (1/3)), with the same limits, where Politis-White has no answer:
    too few values, or values that do not vary.
    """
    size = len(values)
    length = _politis_white(values)
    if not math.isfinite(length):
        length = round(size ** (1 / 3))
    return float(min(max(length, 5), max(5, size // 10)))


def stationary_bootstrap(
    size: int, block_length: float, *, seed: int, rounds: int = 10_000
) -> Iterator[npt.NDArray[np.int64]]:
    """Yield row numbers to resample `size` rows: arrays with one round per line, `rounds` in all.

    Blocks start at a random row, have a geometric length with mean `block_length`, and continue
    at the first row after the last one. The same arguments always give the same numbers.
    """
    size = whole_number("size", size, minimum=1)
    rounds = whole_number("rounds", rounds, minimum=1)
    if not (math.isfinite(block_length) and block_length >= 1):
        raise ValueError(f"block_length must be a finite number of at least 1, got {block_length}")
    return _draw(size, block_length, whole_number("seed", seed, minimum=0), rounds)


def _draw(
    size: int, block_length: float, seed: int, rounds: int
) -> Iterator[npt.NDArray[np.int64]]:
    random = stream(seed, "bootstrap")
    position = np.arange(size)
    for done in range(0, rounds, CHUNK):
        shape = (min(CHUNK, rounds - done), size)
        starts_block = random.random(shape) < 1 / block_length
        starts_block[:, 0] = True
        first_row = random.integers(size, size=shape)
        # For each position: where its block started.
        origin = np.maximum.accumulate(np.where(starts_block, position, 0), axis=1)
        yield (np.take_along_axis(first_row, origin, axis=1) + position - origin) % size


def _politis_white(values: Floats) -> float:
    from arch.bootstrap import optimal_block_length  # slow to import, so only when used

    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore", RuntimeWarning)  # 0 / 0 gives NaN, which the caller handles
        try:
            # Measured from the first value, equal values are exactly 0 instead of rounding errors.
            shifted = values - values[:1]
            return float(optimal_block_length(shifted)["stationary"].iloc[0])
        except ValueError:  # too few values
            return math.nan

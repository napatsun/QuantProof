"""Input checks shared by the indicators, the sentiment score and the metrics.

Bad input raises an error that names the position. Nothing is repaired or filled here.
"""

import operator
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd

type Floats = npt.NDArray[np.float64]


def whole_number(name: str, value: Any, *, minimum: int) -> int:
    """Return `value` as an int, or raise if it is not a whole number of at least `minimum`."""
    if isinstance(value, bool):
        raise TypeError(f"{name} must be a whole number, got {value!r}")
    try:
        number = operator.index(value)
    except TypeError:
        raise TypeError(f"{name} must be a whole number, got {value!r}") from None
    if number < minimum:
        raise ValueError(f"{name} must be at least {minimum}, got {number}")
    return number


def check_index(name: str, index: pd.Index) -> None:
    """The rows must be in time order, one row for each time."""
    if not (index.is_monotonic_increasing and index.is_unique):
        raise ValueError(f"{name}: the index must be in ascending order without duplicates")


def price_values(name: str, prices: pd.Series) -> Floats:
    """Prices as floats. Every row needs a price."""
    values = _series_values(name, prices)
    _raise_at(name, prices.index, np.isnan(values), "is missing")
    _check_prices(name, values, prices.index)
    return values


def finite_values(name: str, series: pd.Series) -> Floats:
    """Numbers of any sign as floats. Every row needs one."""
    values = _series_values(name, series)
    _raise_at(name, series.index, np.isnan(values), "is missing")
    _raise_at(name, series.index, np.isinf(values), "must be a finite number")
    return values


def volume_values(volume: pd.Series) -> Floats:
    """Volumes as floats. A row may be empty (NaN)."""
    values = _series_values("volume", volume)
    _raise_at("volume", volume.index, (values < 0) | np.isinf(values), "must be 0 or more")
    return values


def universe_values(name: str, prices: pd.DataFrame) -> Floats:
    """Prices of many stocks, one per column. A row may be empty (NaN) on any day."""
    if not isinstance(prices, pd.DataFrame):
        raise TypeError(f"{name} must be a pandas DataFrame, got {type(prices).__name__}")
    check_index(name, prices.index)
    if not prices.columns.is_unique:
        raise ValueError(f"{name}: a stock appears in more than one column")
    values: Floats = prices.to_numpy(dtype=np.float64, na_value=np.nan)
    for number, column in enumerate(prices.columns):
        _check_prices(f"{name}[{column!r}]", values[:, number], prices.index)
    return values


def first_value(values: Floats) -> int:
    """Position of the first value that is not NaN, or the length if there is none."""
    present = np.flatnonzero(~np.isnan(values))
    return int(present[0]) if present.size else len(values)


def _series_values(name: str, series: pd.Series) -> Floats:
    if not isinstance(series, pd.Series):
        raise TypeError(f"{name} must be a pandas Series, got {type(series).__name__}")
    check_index(name, series.index)
    values: Floats = series.to_numpy(dtype=np.float64, na_value=np.nan)
    return values


def _check_prices(name: str, values: Floats, index: pd.Index) -> None:
    _raise_at(name, index, (values <= 0) | np.isinf(values), "must be a finite number above 0")


def _raise_at(name: str, index: pd.Index, bad: npt.NDArray[np.bool_], problem: str) -> None:
    rows = np.flatnonzero(bad)
    if rows.size:
        row = int(rows[0])
        raise ValueError(
            f"{name} {problem} at {index[row]} (row {row}, counted from 0); "
            f"{rows.size} such row(s) in total"
        )

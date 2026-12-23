"""The 8 built-in strategies (spec 07, section 3).

`STRATEGIES` maps each code to its parameters, their limits, its warm-up and its signals. A signal
is 1 (long) or 0 (cash) at the close of each day and uses rows up to that day only. The rows of the
warm-up are empty, which is what `run_backtest` expects.

All prices are adjusted for splits and dividends. Equal values never meet a condition, except the
exit of `bollinger`. Values that differ only by the rounding of the computer count as equal.
"""

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Literal

import numpy as np
import numpy.typing as npt
import pandas as pd

from quanttouchstone.backtest._random import stream
from quanttouchstone.indicators import bollinger, ema, macd, rsi, sma
from quanttouchstone.indicators._checks import check_index, price_values, whole_number

__all__ = ["STRATEGIES", "Parameter", "ParameterError", "Strategy"]

RSI_PERIOD = 14
PRICE_TOLERANCE = 1e-12  # as a fraction of the close, like the breadth of spec 06, section 8
RSI_TOLERANCE = 1e-9  # in RSI points: small price changes make its rounding errors larger
DECIMALS = 10  # of a decimal parameter, the same as in `config_hash` (spec 04, section 5)

type Params = dict[str, Any]
type Flags = npt.NDArray[np.bool_]


class ParameterError(ValueError):
    """Parameters that a strategy does not accept. The message names each one and its limits."""


@dataclass(frozen=True)
class Parameter:
    name: str
    kind: Literal["integer", "decimal"]
    minimum: int
    maximum: int

    @property
    def limits(self) -> str:
        number = "a whole number" if self.kind == "integer" else "a number"
        return f"{number} from {self.minimum} to {self.maximum}"

    def accepts(self, value: Any) -> bool:
        if isinstance(value, bool) or not isinstance(value, int | float | np.integer | np.floating):
            return False
        if not self.minimum <= value <= self.maximum:  # also refuses NaN and infinity
            return False
        return self.kind == "decimal" or value == int(value)

    def convert(self, value: Any) -> int | float:
        return int(value) if self.kind == "integer" else round(float(value), DECIMALS)


@dataclass(frozen=True)
class Strategy:
    code: str
    parameters: tuple[Parameter, ...]
    _warm_up: Callable[[Params], int]
    _held: Callable[[pd.DataFrame, Params, int], Flags]
    """True on each day that the asset is wanted. It may hold anything during the warm-up."""
    less_than: tuple[tuple[str, str], ...] = ()
    """Pairs of parameters where the first must be below the second."""
    needs_seed: bool = False

    def check(self, params: Mapping[str, Any]) -> Params:
        """The parameters in their declared types, so 2 and 2.0 give the same result.

        Raises one ParameterError that lists everything that is wrong.
        """
        if not isinstance(params, Mapping):
            raise ParameterError(
                f"{self.code}: params must be a mapping, got {type(params).__name__}"
            )
        known = {parameter.name: parameter for parameter in self.parameters}
        problems = []
        checked: Params = {}
        for name, parameter in known.items():
            if name not in params:
                problems.append(f"{name} is missing: it must be {parameter.limits}")
            elif not parameter.accepts(params[name]):
                problems.append(f"{name} must be {parameter.limits}, got {params[name]!r}")
            else:
                checked[name] = parameter.convert(params[name])
        for small, large in self.less_than:
            if small in checked and large in checked and checked[small] >= checked[large]:
                problems.append(
                    f"{small} must be less than {large}, "
                    f"got {small}={checked[small]} and {large}={checked[large]}"
                )
        accepted = ", ".join(f"{name} ({known[name].limits})" for name in known) or "none"
        problems += [
            f"{name!r} is not a parameter: the parameters are {accepted}"
            for name in params
            if name not in known
        ]
        if problems:
            raise ParameterError(f"{self.code}: {'; '.join(problems)}")
        return checked

    def allows(self, checked: Params) -> bool:
        """Whether values that are each within their limits also fit together."""
        return all(checked[small] < checked[large] for small, large in self.less_than)

    def warm_up(self, params: Mapping[str, Any]) -> int:
        """Number of days without a signal at the start of the prices."""
        return self._warm_up(self.check(params))

    def signals(
        self, prices: pd.DataFrame, params: Mapping[str, Any], *, seed: int | None = None
    ) -> pd.Series:
        """1 (long) or 0 (cash) at the close of each day, and NaN during the warm-up.

        `prices` has one row for each day and the columns `adj_close`, `close`, `high` and `low`.
        Only `donchian` reads the last three.

        `seed` is required by `random`. The other strategies ignore it.
        """
        checked = self.check(params)
        if not isinstance(prices, pd.DataFrame):
            raise TypeError(f"prices must be a pandas DataFrame, got {type(prices).__name__}")
        check_index("prices", prices.index)
        if self.needs_seed:
            if seed is None:
                raise ValueError(f"{self.code} needs a seed")
            seed = whole_number("seed", seed, minimum=0)

        values = self._held(prices, checked, seed or 0).astype(np.float64)
        values[: self._warm_up(checked)] = np.nan
        return pd.Series(values, index=prices.index, name="signal")


def _buy_hold(prices: pd.DataFrame, params: Params, seed: int) -> Flags:
    return np.ones(len(prices), dtype=np.bool_)


def _sma_cross(prices: pd.DataFrame, params: Params, seed: int) -> Flags:
    close = prices["adj_close"]
    return _above(sma(close, params["fast"]), sma(close, params["slow"]), close)


def _ema_trend(prices: pd.DataFrame, params: Params, seed: int) -> Flags:
    close = prices["adj_close"]
    return _above(close, ema(close, params["n"]), close)


def _rsi_reversion(prices: pd.DataFrame, params: Params, seed: int) -> Flags:
    value = rsi(prices["adj_close"], RSI_PERIOD).to_numpy()
    return _between(
        enter=value < params["low"] - RSI_TOLERANCE,
        leave=value > params["exit"] + RSI_TOLERANCE,
        start=RSI_PERIOD,
    )


def _macd(prices: pd.DataFrame, params: Params, seed: int) -> Flags:
    close = prices["adj_close"]
    lines = macd(close, params["fast"], params["slow"], params["signal"])
    return _above(lines["macd"], lines["signal"], close)


def _bollinger(prices: pd.DataFrame, params: Params, seed: int) -> Flags:
    close = prices["adj_close"]
    bands = bollinger(close, params["n"], params["k"])
    return _between(
        enter=_above(bands["lower"], close, close),
        leave=~_above(bands["middle"], close, close),  # at the middle line is an exit too
        start=params["n"] - 1,
    )


def _donchian(prices: pd.DataFrame, params: Params, seed: int) -> Flags:
    close = prices["adj_close"]
    factor = price_values("adj_close", close) / price_values("close", prices["close"])
    high = pd.Series(price_values("high", prices["high"]) * factor, index=prices.index)
    low = pd.Series(price_values("low", prices["low"]) * factor, index=prices.index)
    return _between(
        enter=_above(close, high.rolling(params["n"]).max().shift(1), close),
        leave=_above(low.rolling(params["m"]).min().shift(1), close, close),
        start=max(params["n"], params["m"]),
    )


def _random(prices: pd.DataFrame, params: Params, seed: int) -> Flags:
    """One draw for each day, in order, so a day does not depend on how many days follow it.

    A change with probability 1 / hold every day makes each period last `hold` days on average.
    """
    draws = stream(seed, "random").random(len(prices))
    changes = draws < 1 / params["hold"]
    changes[:1] = draws[:1] < 0.5  # the first day: held or not with equal chance
    held: Flags = np.cumsum(changes) % 2 == 1
    return held


def _above(first: pd.Series, second: pd.Series, close: pd.Series) -> Flags:
    """Where `first` is above `second` by more than a rounding error. False where one is empty."""
    difference = first.to_numpy() - second.to_numpy()
    above: Flags = difference > PRICE_TOLERANCE * close.to_numpy()
    return above


def _between(*, enter: Flags, leave: Flags, start: int) -> Flags:
    """Held from each entry until the next exit, in cash before row `start`."""
    held = np.zeros(len(enter), dtype=np.bool_)
    holding = False
    for t in range(start, len(enter)):
        holding = not leave[t] if holding else bool(enter[t])
        held[t] = holding
    return held


def _integer(name: str, minimum: int, maximum: int) -> Parameter:
    return Parameter(name, "integer", minimum, maximum)


STRATEGIES: Mapping[str, Strategy] = MappingProxyType(
    {
        strategy.code: strategy
        for strategy in (
            Strategy("buy_hold", (), lambda p: 0, _buy_hold),
            Strategy(
                "sma_cross",
                (_integer("fast", 5, 50), _integer("slow", 20, 250)),
                lambda p: p["slow"] - 1,
                _sma_cross,
                less_than=(("fast", "slow"),),
            ),
            Strategy("ema_trend", (_integer("n", 20, 250),), lambda p: p["n"] - 1, _ema_trend),
            Strategy(
                "rsi_reversion",
                (_integer("low", 15, 40), _integer("exit", 45, 75)),
                lambda p: RSI_PERIOD,
                _rsi_reversion,
            ),
            Strategy(
                "macd",
                (_integer("fast", 6, 18), _integer("slow", 20, 40), _integer("signal", 5, 15)),
                lambda p: p["slow"] + p["signal"] - 2,
                _macd,
            ),
            Strategy(
                "bollinger",
                (_integer("n", 10, 50), Parameter("k", "decimal", 1, 3)),
                lambda p: p["n"] - 1,
                _bollinger,
            ),
            Strategy(
                "donchian",
                (_integer("n", 10, 100), _integer("m", 5, 50)),
                lambda p: max(p["n"], p["m"]),
                _donchian,
            ),
            Strategy("random", (_integer("hold", 5, 20),), lambda p: 0, _random, needs_seed=True),
        )
    }
)

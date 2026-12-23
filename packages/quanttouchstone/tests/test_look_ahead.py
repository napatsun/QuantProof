"""Finding signals that use the future (spec 07, section 9.5; 12, section 4)."""

from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd
import pytest
from quanttouchstone.audit.gates import look_ahead_gate, verdict
from quanttouchstone.audit.look_ahead import look_ahead
from quanttouchstone.backtest.strategies import STRATEGIES
from quanttouchstone.montecarlo.markets import simulate_market

USUAL: dict[str, dict[str, Any]] = {
    "buy_hold": {},
    "sma_cross": {"fast": 20, "slow": 100},
    "ema_trend": {"n": 50},
    "rsi_reversion": {"low": 30, "exit": 55},
    "macd": {"fast": 12, "slow": 26, "signal": 9},
    "bollinger": {"n": 20, "k": 2.0},
    "donchian": {"n": 55, "m": 20},
    "random": {"hold": 10},
}


def market(days: int = 552, seed: int = 1) -> pd.DataFrame:
    return simulate_market(
        "gbm", days=days, volatility=0.16, mean_return=0.05, periods_per_year=252, seed=seed
    )


def honest(prices: pd.DataFrame) -> pd.Series:
    return STRATEGIES["sma_cross"].signals(prices, {"fast": 5, "slow": 20})


def tomorrow(prices: pd.DataFrame) -> pd.Series:
    """Held if the next close is higher."""
    close = prices["adj_close"]
    return (close.shift(-1) > close).astype(float)


def late_average(prices: pd.DataFrame) -> pd.Series:
    """The signal of tomorrow. The last day has none."""
    return honest(prices).shift(-1)


def hidden_average(prices: pd.DataFrame) -> pd.Series:
    """The same, with the last day filled to hide it."""
    return late_average(prices).ffill()


def keeps_winners(prices: pd.DataFrame) -> pd.Series:
    """Does not sell if tomorrow rises. This differs on a few days only."""
    signal = honest(prices)
    return signal.mask((signal == 0) & (signal.shift(1) == 1) & (tomorrow(prices) == 1), 1.0)


@pytest.mark.parametrize("code", STRATEGIES)
@pytest.mark.parametrize("warm_up_days", [0, 252])
def test_every_built_in_strategy_passes(code: str, warm_up_days: int) -> None:
    prices = market()
    result = look_ahead(
        lambda known: STRATEGIES[code].signals(known, USUAL[code], seed=7),
        prices,
        warm_up_days=warm_up_days,
    )
    assert (result.changed, result.first_cut, result.first_signal) == (0, None, None)
    assert result.checked == result.total == len(prices) - warm_up_days - 1
    assert look_ahead_gate(result).status == "pass"


@pytest.mark.parametrize("cheat", [tomorrow, late_average, hidden_average, keeps_winners])
def test_a_strategy_outside_the_registry_that_cheats_is_invalid(
    cheat: Callable[[pd.DataFrame], pd.Series],
) -> None:
    prices = market()
    result = look_ahead(cheat, prices, warm_up_days=252)
    gate = look_ahead_gate(result)
    assert gate.status == "fail"
    assert gate.value == result.changed > 0
    assert verdict([gate]) == "INVALID"

    # The first problem, found again day by day.
    full = cheat(prices)
    for cut in range(252, len(prices) - 1):
        again = cheat(prices.iloc[: cut + 1])
        wrong = [day for day in again.index if not same(again[day], full[day])]
        if wrong:
            assert (result.first_cut, result.first_signal) == (prices.index[cut], wrong[0])
            break
    else:
        pytest.fail("the cheat changes no signal")
    assert gate.reason_args == {
        "cut_date": prices.index[cut].date().isoformat(),
        "signal_date": wrong[0].date().isoformat(),
        "changed": result.changed,
        "checked": 299,
    }


def same(first: float, second: float) -> bool:
    return first == second or (np.isnan(first) and np.isnan(second))


def test_the_day_of_the_cut_is_included() -> None:
    """The signal of tomorrow only shows on the last day of the known prices."""
    result = look_ahead(tomorrow, market(), warm_up_days=252)
    assert result.first_cut == result.first_signal


def test_an_empty_signal_is_not_a_number() -> None:
    """Empty on the last day only, and a number once the next day is known."""

    def signals(prices: pd.DataFrame) -> pd.Series:
        values = pd.Series(1.0, index=prices.index)
        values.iloc[-1] = np.nan
        return values

    assert look_ahead(signals, market(10)).changed == 9


def test_the_last_day_and_the_warm_up_are_not_cut() -> None:
    seen = []

    def signals(prices: pd.DataFrame) -> pd.Series:
        seen.append(len(prices))
        return pd.Series(0.0, index=prices.index)

    result = look_ahead(signals, market(10), warm_up_days=6)
    assert seen == [10, 7, 8, 9]
    assert (result.checked, result.total) == (3, 3)


def test_sample() -> None:
    prices = market(1_252)
    sizes: list[int] = []

    def signals(known: pd.DataFrame) -> pd.Series:
        sizes.append(len(known))
        return honest(known)

    result = look_ahead(signals, prices, warm_up_days=252, cuts="sample", seed=3)
    cuts = [size - 1 for size in sizes[1:]]
    assert result.total == 999
    assert result.checked == len(set(cuts)) == 40
    assert cuts == sorted(cuts)
    assert 252 <= cuts[0] <= cuts[-1] < 1_251
    full = honest(prices).to_numpy()
    assert sum(full[cut] != full[cut - 1] for cut in cuts) >= 20

    first, sizes[:] = sizes[:], []
    look_ahead(signals, prices, warm_up_days=252, cuts="sample", seed=3)
    assert sizes == first
    sizes.clear()
    look_ahead(signals, prices, warm_up_days=252, cuts="sample", seed=4)
    assert sizes != first
    assert look_ahead(tomorrow, prices, warm_up_days=252, cuts="sample").changed > 0


def test_sample_of_a_short_market_without_changes() -> None:
    def signals(prices: pd.DataFrame) -> pd.Series:
        return pd.Series(1.0, index=prices.index)

    result = look_ahead(signals, market(10), cuts="sample")
    assert (result.checked, result.total) == (9, 9)


def test_wrong_input() -> None:
    prices = market(10)
    with pytest.raises(ValueError, match="cuts must be"):
        look_ahead(honest, prices, cuts="some")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="at least 2 days"):
        look_ahead(honest, prices, warm_up_days=9)
    with pytest.raises(ValueError, match="same days"):
        look_ahead(lambda known: honest(known).iloc[1:], prices)

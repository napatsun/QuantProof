"""Simulated markets (spec 07, section 6.4)."""

import math
from typing import Any

import numpy as np
import pandas as pd
import pytest
from quanttouchstone.backtest import US_COSTS, run_backtest
from quanttouchstone.montecarlo._random import STREAMS, stream
from quanttouchstone.montecarlo.markets import _directions, _relative_volatility, simulate_market

MODELS = ["gbm", "regime"]
both = pytest.mark.parametrize("model", MODELS)


def simulate(model: str, **changes: Any) -> pd.DataFrame:
    options: dict[str, Any] = {
        "days": 1_260,
        "volatility": 0.2,
        "mean_return": 0.05,
        "periods_per_year": 252,
        "seed": 42,
    }
    return simulate_market(model, **(options | changes))


def log_returns(prices: pd.DataFrame) -> np.ndarray:
    return np.diff(np.log(prices["close"].to_numpy()))


def autocorrelation(values: np.ndarray, lag: int) -> float:
    return float(np.corrcoef(values[lag:], values[:-lag])[0, 1])


@both
@pytest.mark.parametrize(("volatility", "periods"), [(0.1, 252), (0.2, 252), (0.6, 365)])
def test_volatility_and_mean_return(model: str, volatility: float, periods: int) -> None:
    prices = simulate(model, days=200_000, volatility=volatility, periods_per_year=periods)
    returns = log_returns(prices)
    assert returns.std() * math.sqrt(periods) == pytest.approx(volatility, rel=0.02)
    years = len(returns) / periods
    # mu is the expected simple return, so the log return is lower by half the variance.
    expected = 0.05 - volatility**2 / 2
    assert returns.mean() * periods == pytest.approx(expected, abs=4 * volatility / years**0.5)


@both
def test_volatility_of_short_markets(model: str) -> None:
    """The average over many markets, so the first days of the regime model matter."""
    squares = [np.mean(log_returns(simulate(model, days=60, seed=s)) ** 2) for s in range(400)]
    assert math.sqrt(np.mean(squares) * 252) == pytest.approx(0.2, rel=0.06)


@both
def test_returns_have_no_autocorrelation(model: str) -> None:
    returns = log_returns(simulate(model, days=100_000))
    for lag in (1, 2, 5, 20):
        assert abs(autocorrelation(returns, lag)) < 0.02


def test_only_the_regime_model_has_volatile_periods() -> None:
    sizes = {model: np.abs(log_returns(simulate(model, days=50_000))) for model in MODELS}
    assert abs(autocorrelation(sizes["gbm"], 1)) < 0.02
    assert autocorrelation(sizes["regime"], 1) > 0.1


def test_regime_has_the_proportions_of_the_demo() -> None:
    volatility = _relative_volatility(np.random.default_rng(1).random(400_000))
    calm, turbulent = np.unique(volatility)
    assert turbulent / calm == pytest.approx(0.018 / 0.007)
    in_turbulence = volatility == turbulent
    assert in_turbulence.mean() == pytest.approx(0.008 / 0.028, abs=0.02)
    assert in_turbulence[1:][in_turbulence[:-1]].mean() == pytest.approx(0.980, abs=0.002)
    assert (~in_turbulence)[1:][~in_turbulence[:-1]].mean() == pytest.approx(0.992, abs=0.002)
    assert np.mean(volatility**2) == pytest.approx(1, abs=0.04)


@both
def test_open_does_not_predict_the_rest_of_the_day(model: str) -> None:
    prices = simulate(model, days=100_000)
    overnight = np.log(prices["open"].to_numpy()[1:] / prices["close"].to_numpy()[:-1])
    intraday = np.log(prices["close"] / prices["open"]).to_numpy()[1:]
    assert abs(np.corrcoef(overnight, intraday)[0, 1]) < 0.02


@both
@pytest.mark.parametrize("seed", range(5))
def test_prices_are_valid(model: str, seed: int) -> None:
    prices = simulate(model, seed=seed, volatility=0.8)
    assert list(prices.columns) == ["open", "high", "low", "close", "adj_close"]
    assert np.isfinite(prices.to_numpy()).all()
    assert (prices["low"] > 0).all()
    assert (prices["low"] <= prices[["open", "close"]].min(axis=1)).all()
    assert (prices["high"] >= prices[["open", "close"]].max(axis=1)).all()
    pd.testing.assert_series_equal(prices["close"], prices["adj_close"], check_names=False)


@both
def test_works_in_a_backtest(model: str) -> None:
    prices = simulate(model)
    result = run_backtest(
        prices,
        pd.Series(1.0, index=prices.index),
        symbol="SIM",
        currency="USD",
        periods_per_year=252,
        costs=US_COSTS,
        rf=0.02,
    )
    assert len(result.returns) == 1_259


def test_days() -> None:
    assert simulate("gbm").index.day_of_week.max() == 4
    assert set(simulate("gbm", periods_per_year=365).index.day_of_week) == set(range(7))


@both
def test_same_seed_same_market(model: str) -> None:
    pd.testing.assert_frame_equal(simulate(model), simulate(model))
    assert not simulate(model).equals(simulate(model, seed=43))


def test_models_use_different_numbers() -> None:
    first, second = (log_returns(simulate(model, days=5_000)) for model in MODELS)
    assert abs(np.corrcoef(first, second)[0, 1]) < 0.05


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("days", 1),
        ("volatility", 0),
        ("volatility", math.nan),
        ("mean_return", math.inf),
        ("periods_per_year", 0),
        ("seed", -1),
    ],
)
def test_bad_arguments(name: str, value: float) -> None:
    with pytest.raises(ValueError, match=name):
        simulate("gbm", **{name: value})


def test_unknown_model() -> None:
    with pytest.raises(ValueError, match="gbm or regime"):
        simulate("garch")


@pytest.mark.parametrize("sharpe", [0.8, 1.6, 2.4, 3.2])
def test_sharpe_of_someone_who_knows_the_trend(sharpe: float) -> None:
    """Long or short with the trend, without costs, above the mean return of the market."""
    days = 400_000
    returns = log_returns(simulate("gbm", days=days, mean_return=0.02, trend_sharpe=sharpe))
    up = _directions(stream(42, "trend_market").random(days))[1:]
    earned = up * (returns - (0.02 - 0.2**2 / 2) / 252)
    found = earned.mean() / earned.std() * math.sqrt(252)
    assert found == pytest.approx(sharpe, abs=4 * math.sqrt(252 / days))


def test_length_of_the_trends() -> None:
    up = _directions(np.random.default_rng(1).random(2_000_000))
    changes = np.flatnonzero(np.diff(up))
    assert np.diff(changes).mean() == pytest.approx(125, rel=0.04)
    assert set(np.unique(up)) == {-1, 1}
    first = [_directions(np.random.default_rng(seed).random(2))[0] for seed in range(2_000)]
    assert np.mean(first) == pytest.approx(0, abs=0.09)


def test_a_trend_only_adds_to_the_gbm() -> None:
    """The step is S * daily volatility / sqrt(A), up or down, on top of the same noise."""
    plain, trend = simulate("gbm"), simulate("gbm", trend_sharpe=1.6)
    steps = log_returns(trend) - log_returns(plain)
    assert np.abs(steps) == pytest.approx(1.6 * 0.2 / 252, rel=1e-6)
    pd.testing.assert_frame_equal(simulate("gbm", trend_sharpe=0), plain)
    assert (trend["low"] <= trend[["open", "close"]].min(axis=1)).all()
    assert (trend["high"] >= trend[["open", "close"]].max(axis=1)).all()


@pytest.mark.parametrize("sharpe", [-1, math.nan, math.inf])
def test_bad_trend(sharpe: float) -> None:
    with pytest.raises(ValueError, match="trend_sharpe must be"):
        simulate("gbm", trend_sharpe=sharpe)


def test_no_trend_in_the_regime_model() -> None:
    with pytest.raises(ValueError, match="needs the gbm model"):
        simulate("regime", trend_sharpe=1)


def test_the_older_streams_stay_the_same() -> None:
    """A new stream goes to the end, so no older result changes."""
    assert [int(stream(42, name).integers(2**31)) for name in STREAMS] == [
        1754848187,
        1437977203,
        1995730505,
        1452523419,
        152828294,
        1706869571,
        545492660,
    ]

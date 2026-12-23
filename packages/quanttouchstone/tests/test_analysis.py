"""Bootstrap of Sharpe, CAGR and maximum drawdown (spec 07, section 6.1)."""

import math
from dataclasses import astuple

import numpy as np
import pandas as pd
import pytest
from quanttouchstone.metrics import sharpe_interval
from quanttouchstone.montecarlo import mean_block_length, stationary_bootstrap
from quanttouchstone.montecarlo.analysis import Bootstrap, bootstrap

LEVELS = [0.025, 0.05, 0.25, 0.5, 0.75, 0.95, 0.975]


def series(values: np.ndarray) -> pd.Series:
    return pd.Series(values, index=pd.bdate_range("2020-01-01", periods=len(values)))


def random_returns(size: int, seed: int = 1) -> pd.Series:
    return series(np.random.default_rng(seed).normal(0.0005, 0.01, size))


def run(returns: pd.Series, excess: pd.Series | None = None, **changes: float) -> Bootstrap:
    options = {"periods_per_year": 252, "seed": 42, "rounds": 1_000} | changes
    return bootstrap(returns, returns - 0.0001 if excess is None else excess, **options)


def test_same_as_a_loop() -> None:
    returns = random_returns(80)
    excess = returns - 0.0001
    result = run(returns, excess, rounds=300, drawdown_level=-0.05)

    days, extra = returns.tolist(), excess.tolist()
    sharpes, growths, drawdowns = [], [], []
    length = mean_block_length(excess.to_numpy())
    for chunk in stationary_bootstrap(80, length, seed=42, rounds=300):
        for rows in chunk:
            chosen = [extra[row] for row in rows]
            mean = math.fsum(chosen) / 80
            deviation = math.sqrt(math.fsum((x - mean) ** 2 for x in chosen) / 79)
            sharpes.append(mean / deviation * math.sqrt(252))
            value = high = 1.0
            worst = 0.0
            for row in rows:
                value *= 1 + days[row]
                high = max(high, value)
                worst = min(worst, value / high - 1)
            growths.append(value ** (252 / 80) - 1)
            drawdowns.append(worst)

    assert result.sharpe is not None
    assert result.cagr is not None
    assert astuple(result.sharpe) == pytest.approx(np.quantile(sharpes, LEVELS))
    assert astuple(result.cagr) == pytest.approx(np.quantile(growths, LEVELS))
    assert astuple(result.max_drawdown) == pytest.approx(np.quantile(drawdowns, LEVELS))
    assert result.drawdown_probability == sum(x < -0.05 for x in drawdowns) / 300
    assert 0 < result.drawdown_probability < 1
    assert (result.block_length, result.sharpe_rounds, result.rounds) == (length, 300, 300)


def test_sharpe_interval_is_that_of_the_metrics() -> None:
    returns = random_returns(300)
    interval = sharpe_interval(returns, rf=0, periods_per_year=252, seed=7, rounds=1_000)
    result = run(returns, returns, seed=7)
    assert result.sharpe is not None
    assert (result.sharpe.p2_5, result.sharpe.p97_5) == (interval.low, interval.high)
    assert result.sharpe_rounds == interval.rounds_used


def test_sharpe_interval_has_not_changed() -> None:
    """Recorded before the other Monte Carlo methods and their streams existed."""
    returns = series(0.001 + 0.01 * np.sin(np.arange(1, 101)))
    interval = sharpe_interval(returns, rf=0.02, periods_per_year=252, seed=42, rounds=1_000)
    assert (interval.low, interval.high) == pytest.approx((0.5121767728580158, 3.5620874127131708))


def test_few_trades_leave_out_the_sharpe_ratio_only() -> None:
    """Most rounds miss the only 3 days in the market, so over 5% have no Sharpe ratio."""
    values = np.zeros(500)
    values[200:203] = [0.01, -0.3, 0.02]
    result = run(series(values), series(values))
    assert result.sharpe is None
    assert 0 < result.sharpe_rounds < 950
    assert result.rounds == 1_000
    assert result.cagr is not None
    assert result.cagr.p2_5 < 0
    assert result.max_drawdown.p2_5 < -0.2
    # All rounds count: a round without a trade has no drawdown.
    assert 0 < result.drawdown_probability <= result.sharpe_rounds / 1_000


def test_a_few_skipped_rounds_keep_the_sharpe_ratio() -> None:
    values = np.zeros(500)
    values[[50, 175, 300, 425]] = [0.01, -0.01, 0.02, 0.005]
    result = run(series(values), series(values))
    assert result.sharpe is not None
    assert 950 <= result.sharpe_rounds < 1_000


def test_no_trades() -> None:
    zeros = series(np.zeros(500))
    result = run(zeros, zeros)
    assert (result.sharpe, result.sharpe_rounds) == (None, 0)
    assert result.cagr is not None
    assert set(astuple(result.cagr)) == set(astuple(result.max_drawdown)) == {0.0}
    assert result.drawdown_probability == 0


@pytest.mark.parametrize(("size", "enough"), [(1, False), (30, False), (59, False), (60, True)])
def test_short_series(size: int, enough: bool) -> None:
    result = run(random_returns(size))
    assert (result.sharpe is not None) == (result.cagr is not None) == enough
    assert result.sharpe_rounds == (1_000 if enough else 0)
    assert result.max_drawdown.p2_5 <= result.max_drawdown.p97_5 <= 0
    assert result.block_length == pytest.approx(5, abs=1)


def test_loss_of_everything() -> None:
    returns = random_returns(100)
    returns.iloc[50] = -1
    result = run(returns)
    assert result.cagr is not None
    assert result.cagr.p2_5 == result.max_drawdown.p2_5 == -1


def test_same_seed_same_result() -> None:
    returns = random_returns(100)
    assert run(returns) == run(returns)
    assert run(returns) != run(returns, seed=43)


def test_bad_arguments() -> None:
    returns = random_returns(100)
    for level in (0, 0.2, -1, math.nan):
        with pytest.raises(ValueError, match="drawdown_level"):
            run(returns, drawdown_level=level)
    with pytest.raises(ValueError, match="same index"):
        run(returns, returns.iloc[1:])
    with pytest.raises(ValueError, match="at least 1 row"):
        run(returns.iloc[:0])
    with pytest.raises(ValueError, match="rounds"):
        run(returns, rounds=0)

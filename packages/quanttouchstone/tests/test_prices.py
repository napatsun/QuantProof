"""Price simulator (spec 07, section 6.5; reference values in spec 12, section 2).

How a simulated number is compared with its reference: the difference may be at most 4 standard
errors (`WIDE`), and the standard error comes from the number of rounds n.

- a probability p: sqrt(p * (1 - p) / n)
- a mean: standard deviation of the final price / sqrt(n)
- the quantile at level q: sqrt(q * (1 - q) / n) / density of the final price at that quantile

The final price is lognormal: ln(S_T / S) has mean m = (mu - sigma^2 / 2) * T and standard deviation
v = sigma * sqrt(T). Its density at x is phi((ln(x / S) - m) / v) / (x * v). The reference for the
touch probability was itself simulated, with 1,000,000 rounds, so both errors are added as squares.
"""

import math
from statistics import NormalDist
from typing import Any

import numpy as np
import pandas as pd
import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st
from quanttouchstone.backtest import BacktestError
from quanttouchstone.montecarlo import mean_block_length, stationary_bootstrap
from quanttouchstone.montecarlo._random import STREAMS, stream
from quanttouchstone.montecarlo.prices import (
    PriceModel,
    PriceSimulation,
    _gbm,
    _kurtosis,
    _with_mean,
    simulate_prices,
)
from quanttouchstone.synthetic import build_demo_data

WIDE = 4
ROUNDS = 100_000
LEVELS = [0.05, 0.25, 0.5, 0.75, 0.95]
NORMAL = NormalDist()

# S = 100, mu = 0.05, sigma = 0.20, A = 252, 63 days, target 110
QUANTILES = [85.47165695, 94.18125883, 100.7528195, 107.7829153, 118.7660449]
MEAN = 101.2578452
CLOSE_ABOVE = 0.1899442387
TOUCH = 0.3295
TOUCH_ROUNDS = 1_000_000
SIGMA, YEARS = 0.20, 63 / 252
M, V = (0.05 - SIGMA**2 / 2) * YEARS, SIGMA * math.sqrt(YEARS)


def history(returns: np.ndarray, last: float = 100.0) -> pd.DataFrame:
    """Prices with these log returns that end at `last`."""
    path = np.concatenate([[0.0], np.cumsum(returns)])
    close = last * np.exp(path - path[-1])
    days = pd.bdate_range("2020-01-01", periods=len(close))
    return pd.DataFrame({"close": close, "adj_close": close}, index=days)


def random_history(size: int = 756, volatility: float = SIGMA, seed: int = 1) -> pd.DataFrame:
    """Returns with large moves, and exactly this yearly volatility in the sample."""
    values = np.random.default_rng(seed).standard_t(4, size)
    values = (values - values.mean()) / values.std(ddof=1)
    return history(0.0003 + values * volatility / math.sqrt(252))


def run(prices: pd.DataFrame | None = None, **changes: Any) -> PriceSimulation:
    options: dict[str, Any] = {"periods_per_year": 252, "seed": 42, "rounds": 1_000}
    if "mu" not in changes:
        options["rf"] = 0.02
    return simulate_prices(random_history() if prices is None else prices, **(options | changes))


def models(result: PriceSimulation) -> list[PriceModel]:
    return [result.gbm, result.bootstrap]


def probabilities(result: PriceSimulation) -> list[float | None]:
    return [
        value
        for model in models(result)
        for value in (model.close_above_probability, model.touch_probability)
    ]


def assert_same(first: PriceSimulation, second: PriceSimulation) -> None:
    assert probabilities(first) == probabilities(second)
    for one, other in zip(models(first), models(second), strict=True):
        pd.testing.assert_frame_equal(one.fan, other.fan)


# ---------- GBM against the theory ----------


def test_reference_values_follow_from_the_formula() -> None:
    quantiles = [100 * math.exp(M + V * NORMAL.inv_cdf(q)) for q in LEVELS]
    assert quantiles == pytest.approx(QUANTILES, rel=1e-6)
    assert 100 * math.exp(0.05 * YEARS) == pytest.approx(MEAN, rel=1e-6)
    above = 1 - NORMAL.cdf((math.log(1.1) - M) / V)
    assert above == pytest.approx(CLOSE_ABOVE, rel=1e-6)


def test_gbm_matches_the_reference_values() -> None:
    # The shortest history allowed, because the bootstrap of a long one is slow in this many rounds.
    result = run(random_history(252), mu=0.05, lookback_days=252, target_price=110, rounds=ROUNDS)
    assert (result.start_price, result.volatility) == pytest.approx((100, SIGMA))
    final = result.gbm.fan.iloc[-1]
    for level, value, expected in zip(LEVELS, final, QUANTILES, strict=True):
        density = NORMAL.pdf((math.log(expected / 100) - M) / V) / (expected * V)
        error = math.sqrt(level * (1 - level) / ROUNDS) / density
        assert value == pytest.approx(expected, abs=WIDE * error)

    error = math.sqrt(CLOSE_ABOVE * (1 - CLOSE_ABOVE) / ROUNDS)
    assert result.gbm.close_above_probability == pytest.approx(CLOSE_ABOVE, abs=WIDE * error)
    error = math.sqrt(TOUCH * (1 - TOUCH) * (1 / ROUNDS + 1 / TOUCH_ROUNDS))
    assert result.gbm.touch_probability == pytest.approx(TOUCH, abs=WIDE * error)


def test_gbm_mean_price_matches_the_reference_value() -> None:
    chunks = _gbm(M / 63, V / math.sqrt(63), 63, seed=42, rounds=ROUNDS)
    final = np.concatenate([100 * np.exp(chunk.sum(axis=1)) for chunk in chunks])
    assert len(final) == ROUNDS
    error = MEAN * math.sqrt(math.exp(V**2) - 1) / math.sqrt(ROUNDS)
    assert final.mean() == pytest.approx(MEAN, abs=WIDE * error)


# ---------- Block bootstrap ----------


@settings(deadline=None)
@given(seed=st.integers(0, 1_000), mean=st.floats(-0.01, 0.01))
def test_shift_changes_only_the_mean(seed: int, mean: float) -> None:
    returns = np.random.default_rng(seed).standard_t(4, 300) * 0.01
    shifted = _with_mean(returns, mean)
    assert shifted.mean() == pytest.approx(mean, abs=1e-15)
    assert shifted.std(ddof=1) == pytest.approx(returns.std(ddof=1), rel=1e-12)
    assert _kurtosis(shifted) == pytest.approx(_kurtosis(returns), rel=1e-9)


@pytest.mark.parametrize("target", [92.0, 108.0])
def test_bootstrap_is_the_same_as_a_loop(target: float) -> None:
    prices = random_history(300)
    result = run(prices, mu=0.05, horizon_days=20, target_price=target, rounds=300)
    past = np.diff(np.log(prices["adj_close"].to_numpy()))
    # The mean asked for is (mu - sigma^2 / 2) / A.
    shift = (0.05 - past.var(ddof=1) * 252 / 2) / 252 - past.mean()
    paths, above, touched = [], 0, 0
    for chunk in stationary_bootstrap(300, mean_block_length(past), seed=42, rounds=300):
        for rows in chunk:
            path = [100.0]
            for row in rows[:20]:
                path.append(path[-1] * math.exp(past[row] + shift))
            paths.append(path)
            above += path[-1] > target
            touched += any(p >= target if target > 100 else p <= target for p in path[1:])
    expected = np.quantile(paths, LEVELS, axis=0).T
    np.testing.assert_allclose(result.bootstrap.fan.to_numpy(), expected, rtol=1e-12)
    assert result.bootstrap.close_above_probability == above / 300
    assert result.bootstrap.touch_probability == touched / 300
    assert 0 < touched < 300


def test_historical_mu_does_not_move_the_returns() -> None:
    prices = random_history()
    past = np.diff(np.log(prices["adj_close"].to_numpy()))
    result = run(prices, mu="historical")
    assert result.mu == pytest.approx(past.mean() * 252 + SIGMA**2 / 2)
    drift = (result.mu - result.volatility**2 / 2) / 252
    np.testing.assert_allclose(_with_mean(past, drift), past, atol=1e-15)


# ---------- Rules that always hold ----------


@settings(deadline=None, max_examples=25)
@given(
    seed=st.integers(0, 1_000),
    target=st.floats(50, 200).filter(lambda price: price != 100),
    mu=st.floats(-1, 1),
    horizon=st.integers(5, 252),
)
@example(seed=182, target=53.0, mu=0.0, horizon=182)
def test_order_of_quantiles_and_probabilities(
    seed: int, target: float, mu: float, horizon: int
) -> None:
    prices = random_history(300)
    result = run(prices, seed=seed, mu=mu, target_price=target, horizon_days=horizon, rounds=200)
    for model in models(result):
        assert (np.diff(model.fan.to_numpy(), axis=1) >= 0).all()
        above, touch = model.close_above_probability, model.touch_probability
        assert above is not None
        assert touch is not None
        # In rounds, because 1 - 0.995 is a little more than 0.005 in floating point.
        ends_above, touches = round(above * 200), round(touch * 200)
        # A path that ends beyond the target has touched it.
        assert 200 >= touches >= (ends_above if target > 100 else 200 - ends_above) >= 0


@pytest.mark.parametrize("factor", [0.001, 0.37, 1_000])
@pytest.mark.parametrize("target", [90.0, 110.0])
def test_scale_of_the_prices_does_not_matter(factor: float, target: float) -> None:
    prices = random_history()
    result = run(prices, target_price=target)
    scaled = run(prices * factor, target_price=target * factor)
    assert probabilities(scaled) == probabilities(result)
    np.testing.assert_allclose(scaled.gbm.fan, result.gbm.fan * factor)
    np.testing.assert_allclose(scaled.bootstrap.fan, result.bootstrap.fan * factor)


def test_fan_covers_every_day_from_the_start() -> None:
    result = run(horizon_days=30)
    for model in models(result):
        assert list(model.fan.columns) == ["p5", "p25", "p50", "p75", "p95"]
        assert list(model.fan.index) == list(range(31))
        assert set(model.fan.loc[0]) == {result.start_price}
        assert (model.fan.loc[30, "p95"] - model.fan.loc[30, "p5"]) > 5


# ---------- Target ----------


def test_target_equal_to_the_start_price() -> None:
    prices = random_history()
    with pytest.raises(ValueError, match="must differ from the start price"):
        run(prices, target_price=float(prices["close"].iloc[-1]))


def test_no_target() -> None:
    result = run()
    assert result.target_price is None
    assert probabilities(result) == [None] * 4


def test_target_does_not_change_the_paths() -> None:
    with_target, without = run(target_price=110), run()
    pd.testing.assert_frame_equal(with_target.gbm.fan, without.gbm.fan)
    pd.testing.assert_frame_equal(with_target.bootstrap.fan, without.bootstrap.fan)


# ---------- Assumptions ----------


def test_assumptions() -> None:
    prices = random_history(1_000)
    result = run(prices, target_price=120, horizon_days=10)
    past = np.diff(np.log(prices["adj_close"].to_numpy()))[-756:]
    assert (result.mu_mode, result.mu) == ("rf", 0.02)
    assert result.volatility == pytest.approx(past.std(ddof=1) * math.sqrt(252))
    assert result.first_day == prices.index[-757].date()
    assert result.last_day == prices.index[-1].date()
    assert (result.lookback_days, result.horizon_days) == (756, 10)
    assert result.block_length == mean_block_length(past)
    deviations = past - past.mean()
    assert result.kurtosis == pytest.approx(np.mean(deviations**4) / np.mean(deviations**2) ** 2)
    assert result.normal_kurtosis == 3
    assert (result.seed, result.rounds, result.target_price) == (42, 1_000, 120)
    assert result.note == "SIMULATION_NOT_FORECAST"


def test_kurtosis() -> None:
    assert _kurtosis(np.array([-1.0, 1.0])) == 1
    assert _kurtosis(np.array([0.0, 0, 0, 0, 1])) == pytest.approx(3.25)  # by hand: 0.0832 / 0.16^2
    assert _kurtosis(np.random.default_rng(1).normal(size=400_000)) == pytest.approx(3, abs=0.05)


def test_starts_at_the_close_but_uses_adjusted_returns() -> None:
    prices = random_history()
    # A dividend: the close falls by 10% while the adjusted close does not.
    prices.loc[prices.index[:400], "close"] *= 1 / 0.9
    prices["adj_close"] *= 0.5
    result = run(prices, target_price=110)
    assert result.start_price == pytest.approx(100)
    assert probabilities(result) == probabilities(run(target_price=110))
    assert result.volatility == pytest.approx(SIGMA)


@pytest.mark.parametrize(
    ("returns", "lookback", "used"),
    [(252, 756, 252), (500, 756, 500), (756, 756, 756), (900, 756, 756), (300, 252, 252)],
)
def test_short_history_uses_what_there_is(returns: int, lookback: int, used: int) -> None:
    assert run(random_history(returns), lookback_days=lookback).lookback_days == used


@pytest.mark.parametrize("rows", [0, 1, 2, 252])  # 252 prices have only 251 returns
def test_too_short_history(rows: int) -> None:
    with pytest.raises(BacktestError, match="at least 252") as error:
        run(random_history().iloc[:rows])
    assert error.value.code == "INSUFFICIENT_DATA"


def test_prices_before_the_lookback_are_not_used() -> None:
    prices = random_history(900)
    changed = prices.copy()
    changed.iloc[: 900 - 756] = math.nan
    assert_same(run(prices, target_price=110), run(changed, target_price=110))


def test_rf_is_required_and_only_for_its_mode() -> None:
    with pytest.raises(BacktestError, match="no default") as error:
        run(mu="rf")
    assert error.value.code == "RF_REQUIRED"
    with pytest.raises(BacktestError):
        simulate_prices(random_history(), periods_per_year=252, seed=42)  # rf is the default mode
    assert run(rf=0.0).mu == 0
    for mu in ("historical", 0.05):
        with pytest.raises(ValueError, match="rf is only"):
            run(mu=mu, rf=0.02)


# ---------- Same seed, same result ----------


def test_same_seed_same_result() -> None:
    assert_same(run(target_price=110), run(target_price=110))
    other = run(target_price=110, seed=43)
    for one, two in zip(models(run(target_price=110)), models(other), strict=True):
        assert not one.fan.equals(two.fan)


def test_other_streams_have_not_changed() -> None:
    """Each was recorded before the next stream was added."""
    recorded = {
        "bootstrap": [0.91427654070248, 0.9760377163074988],
        "permutation": [0.4455442460415908, 0.299157284613381],
        "cost_stress": [0.34151526562155554, 0.8633386406524116],
        "gbm_market": [0.14388676725243765, 0.9936026630305618],
        "regime_market": [0.9852698473425503, 0.17358014147059342],
        "price_gbm": [0.9421947553741798, 0.07929317610024433],
    }
    assert (*recorded, "trend_market") == STREAMS
    for name, values in recorded.items():
        assert stream(42, name).random(2).tolist() == values


# ---------- Prices that do not vary ----------


@pytest.mark.parametrize("growth", [0.0, 0.0004])
@pytest.mark.parametrize("mu", ["historical", 0.05, -1])
def test_no_volatility(growth: float, mu: Any) -> None:
    result = run(history(np.full(300, growth)), mu=mu, target_price=101, horizon_days=63)
    assert result.volatility == 0
    assert result.kurtosis is None
    assert result.block_length == 7  # round(300 ** (1/3)), not one from rounding errors
    assert result.mu == pytest.approx(growth * 252 if mu == "historical" else mu)
    path = 100 * np.exp(result.mu * np.arange(64) / 252)
    for model in models(result):
        np.testing.assert_allclose(model.fan, np.tile(path[:, np.newaxis], 5))
        reached = float(path[-1] > 101)
        assert (model.close_above_probability, model.touch_probability) == (reached, reached)


# ---------- Demo data ----------


@pytest.mark.parametrize(("symbol", "periods"), [("DM01", 252), ("DMCOIN", 365)])
def test_demo_assets(symbol: str, periods: int) -> None:
    table = build_demo_data().prices_daily
    prices = table[table["symbol"] == symbol].set_index("date")
    target = float(prices["close"].iloc[-1]) * 1.1
    result = run(prices, periods_per_year=periods, target_price=target, rounds=2_000)
    returns = np.diff(np.log(prices["adj_close"].to_numpy(dtype=float)[-757:]))
    assert result.start_price == prices["close"].iloc[-1]
    assert result.volatility == pytest.approx(returns.std(ddof=1) * math.sqrt(periods))
    assert result.lookback_days == 756
    assert result.kurtosis is not None
    for model in models(result):
        assert np.isfinite(model.fan.to_numpy()).all()
        assert model.touch_probability is not None
        assert model.close_above_probability is not None
        assert 0 < model.close_above_probability < model.touch_probability < 1
        # Both models have the same expected return, so their medians are close.
        assert model.fan["p50"].iloc[-1] == pytest.approx(result.start_price, rel=0.1)


# ---------- Bad arguments ----------


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("horizon_days", 4),
        ("horizon_days", 253),
        ("lookback_days", 251),
        ("lookback_days", 2_521),
        ("mu", 1.01),
        ("mu", -1.01),
        ("mu", math.nan),
        ("mu", "average"),
        ("rf", math.inf),
        ("target_price", 0),
        ("target_price", -5),
        ("target_price", math.inf),
        ("periods_per_year", 0),
        ("seed", -1),
        ("rounds", 0),
    ],
)
def test_bad_arguments(name: str, value: Any) -> None:
    with pytest.raises(ValueError, match=name):
        run(**{name: value})


@pytest.mark.parametrize("column", ["close", "adj_close"])
def test_missing_price(column: str) -> None:
    prices = random_history()
    prices.loc[prices.index[500], column] = math.nan
    with pytest.raises(ValueError, match=f"{column} is missing at .*row 500"):
        run(prices)

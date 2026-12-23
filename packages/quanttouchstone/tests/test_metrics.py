"""Return and risk metrics (spec 06, section 3).

The checks recalculate every metric with plain loops, without the helpers of the package.
"""

import math
from collections.abc import Callable

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from quanttouchstone.metrics import (
    SharpeInterval,
    cagr,
    calmar,
    conditional_value_at_risk,
    excess_returns,
    max_drawdown,
    sharpe,
    sharpe_interval,
    sortino,
    value_at_risk,
    volatility,
)
from quanttouchstone.synthetic import DemoData, build_demo_data

A = 252
RF = 0.02

# Spec 12, section 2. Never change these to make a test pass.
REFERENCE = {
    "cagr": 0.2742416131,
    "volatility": 0.1131174097,
    "sharpe": 2.024373486,
    "sortino": 3.254094949,
    "max_drawdown": -0.01770737946,
    "calmar": 15.48741945,
    "value_at_risk": 0.008882189856,
    "conditional_value_at_risk": 0.008969239443,
}

METRICS: dict[str, Callable[..., float | None]] = {
    "cagr": lambda r, rf=RF, a=A, w=None: cagr(r, periods_per_year=a),
    "volatility": lambda r, rf=RF, a=A, w=None: volatility(r, periods_per_year=a),
    "sharpe": lambda r, rf=RF, a=A, w=None: sharpe(r, rf=rf, periods_per_year=a, weights=w),
    "sortino": lambda r, rf=RF, a=A, w=None: sortino(r, rf=rf, periods_per_year=a, weights=w),
    "max_drawdown": lambda r, rf=RF, a=A, w=None: max_drawdown(r),
    "calmar": lambda r, rf=RF, a=A, w=None: calmar(r, periods_per_year=a),
    "value_at_risk": lambda r, rf=RF, a=A, w=None: value_at_risk(r),
    "conditional_value_at_risk": lambda r, rf=RF, a=A, w=None: conditional_value_at_risk(r),
}


def series(values: object) -> pd.Series:
    data = np.asarray(values, dtype=float)
    return pd.Series(data, index=pd.bdate_range("2020-01-01", periods=len(data)))


def random_returns(size: int, seed: int = 1, scale: float = 0.01) -> pd.Series:
    return series(np.random.default_rng(seed).normal(0.0005, scale, size))


def loop_metrics(
    returns: list[float], rf: list[float], a: int, weights: list[float] | None = None
) -> dict[str, float]:
    n = len(returns)
    value = peak = 1.0
    drawdown = 0.0
    excess = []
    for t in range(n):
        value *= 1 + returns[t]
        peak = max(peak, value)
        drawdown = min(drawdown, value / peak - 1)
        held = 1.0 if weights is None else weights[t]
        excess.append(returns[t] - held * ((1 + rf[t]) ** (1 / a) - 1))

    def deviation(values: list[float]) -> float:
        mean = math.fsum(values) / n
        return math.sqrt(math.fsum((x - mean) ** 2 for x in values) / (n - 1))

    mean_excess = math.fsum(excess) / n
    downside = math.sqrt(math.fsum(x * x for x in excess if x < 0) / n)
    ordered = sorted(returns)
    place = 0.05 * (n - 1)
    low = int(place)
    quantile = ordered[low] + (place - low) * (ordered[low + 1] - ordered[low])
    tail = [-r for r in returns if r <= quantile]
    growth = value ** (a / n) - 1
    return {
        "cagr": growth,
        "volatility": deviation(returns) * math.sqrt(a),
        "sharpe": mean_excess / deviation(excess) * math.sqrt(a),
        "sortino": mean_excess / downside * math.sqrt(a),
        "max_drawdown": drawdown,
        "calmar": -growth / drawdown,
        "value_at_risk": max(0.0, -quantile),
        "conditional_value_at_risk": max(0.0, math.fsum(tail) / len(tail)),
    }


# ---------- Reference values and loops ----------


@pytest.mark.parametrize("name", METRICS)
def test_reference_values(name: str) -> None:
    returns = pd.Series([0.001 + 0.01 * math.sin(t) for t in range(1, 101)])
    assert METRICS[name](returns) == pytest.approx(REFERENCE[name], rel=1e-6)


@pytest.mark.parametrize("a", [252, 365])
@pytest.mark.parametrize("kind", ["held", "weights"])
def test_metrics_match_a_loop(a: int, kind: str) -> None:
    returns = random_returns(300)
    rf = series(np.linspace(0.01, 0.05, 300))
    weights = None
    if kind == "weights":
        weights = series(np.random.default_rng(2).choice([0.0, 0.5, 1.0, -0.4], 300))
    expected = loop_metrics(
        returns.tolist(), rf.tolist(), a, None if weights is None else weights.tolist()
    )
    for name, metric in METRICS.items():
        assert metric(returns, rf, a, weights) == pytest.approx(expected[name], rel=1e-9), name


# ---------- Excess returns ----------


def test_rf_is_compounded_not_divided() -> None:
    excess = excess_returns(series(np.zeros(3)), rf=0.10, periods_per_year=4)
    assert (1 - excess.iloc[0]) ** 4 == pytest.approx(1.10)


def test_cash_earns_rf_so_it_has_no_excess_return() -> None:
    returns, weights = series([0.0, 0.01, -0.02]), series([0.0, 1.0, 0.5])
    daily = 1.02 ** (1 / A) - 1
    excess = excess_returns(returns, rf=RF, periods_per_year=A, weights=weights)
    np.testing.assert_allclose(excess, [0.0, 0.01 - daily, -0.02 - 0.5 * daily], rtol=1e-12)
    pd.testing.assert_index_equal(excess.index, returns.index)


def test_weight_of_one_is_the_same_as_held() -> None:
    returns = random_returns(100)
    ones = series(np.ones(100))
    for name in ("sharpe", "sortino"):
        assert METRICS[name](returns, w=ones) == METRICS[name](returns)
    options = {"rf": RF, "periods_per_year": A, "seed": 1, "rounds": 100}
    assert sharpe_interval(returns, weights=ones, **options) == sharpe_interval(returns, **options)


def test_rf_must_be_given() -> None:
    returns = random_returns(60)
    for function in (excess_returns, sharpe, sortino):
        with pytest.raises(TypeError, match="rf"):
            function(returns, periods_per_year=A)
        with pytest.raises(TypeError, match="rf is required"):
            function(returns, rf=None, periods_per_year=A)
    with pytest.raises(TypeError, match="rf"):
        sharpe_interval(returns, periods_per_year=A, seed=1)


@pytest.mark.parametrize("rf", [math.nan, math.inf, -1.0])
def test_bad_rf(rf: float) -> None:
    with pytest.raises(ValueError, match="rf must be"):
        sharpe(random_returns(60), rf=rf, periods_per_year=A)
    with pytest.raises(ValueError, match="rf"):
        sharpe(random_returns(60), rf=series(np.full(60, rf)), periods_per_year=A)


def test_rf_and_weights_need_the_dates_of_the_returns() -> None:
    returns = random_returns(60)
    other = series(np.ones(61)).iloc[1:]
    with pytest.raises(ValueError, match="rf must have the same index"):
        sharpe(returns, rf=other * RF, periods_per_year=A)
    with pytest.raises(ValueError, match="weights must have the same index"):
        sharpe(returns, rf=RF, periods_per_year=A, weights=other)


# ---------- Edges ----------


def test_59_returns_have_only_a_drawdown_and_60_have_everything() -> None:
    returns = random_returns(60)
    for name, metric in METRICS.items():
        assert metric(returns) is not None
        assert (metric(returns.iloc[:59]) is None) == (name != "max_drawdown"), name
    options = {"rf": RF, "periods_per_year": A, "seed": 1, "rounds": 100}
    assert sharpe_interval(returns, **options).low is not None
    assert sharpe_interval(returns.iloc[:59], **options) == SharpeInterval(None, None, 0, 100)


@pytest.mark.parametrize("value", [0.0, 0.001, -0.001, 0.1])
def test_constant_returns(value: float) -> None:
    returns = series(np.full(100, value))
    assert volatility(returns, periods_per_year=A) == 0
    assert sharpe(returns, rf=RF, periods_per_year=A) is None
    interval = sharpe_interval(returns, rf=RF, periods_per_year=A, seed=1, rounds=100)
    assert interval == SharpeInterval(None, None, 0, 100)


def test_constant_growth_of_a_price_counts_as_constant() -> None:
    """The returns differ by rounding errors, which must not give a Sharpe ratio of 1e13."""
    returns = series(37.31 * 1.001 ** np.arange(101)).pct_change().iloc[1:]
    assert returns.nunique() > 1
    assert volatility(returns, periods_per_year=A) == 0
    assert sharpe(returns, rf=RF, periods_per_year=A) is None


def test_no_losing_day() -> None:
    returns = series(np.linspace(0.001, 0.01, 100))
    assert max_drawdown(returns) == 0
    assert calmar(returns, periods_per_year=A) is None
    assert sortino(returns, rf=RF, periods_per_year=A) is None
    assert value_at_risk(returns) == 0
    assert conditional_value_at_risk(returns) == 0
    assert sharpe(returns, rf=RF, periods_per_year=A) > 0


def test_losing_everything() -> None:
    returns = random_returns(100)
    returns.iloc[50] = -1.0
    assert cagr(returns, periods_per_year=A) == -1
    assert max_drawdown(returns) == -1
    assert calmar(returns, periods_per_year=A) == -1
    assert all(math.isfinite(metric(returns)) for metric in METRICS.values())


def test_drawdown_counts_the_starting_value() -> None:
    assert max_drawdown(series([-0.1, 0.05])) == pytest.approx(-0.1)


@pytest.mark.parametrize("name", METRICS)
def test_bad_returns(name: str) -> None:
    for bad, problem in ((math.nan, "is missing"), (math.inf, "finite"), (-1.01, "-1 or more")):
        returns = random_returns(100)
        returns.iloc[7] = bad
        with pytest.raises(ValueError, match=f"returns .*{problem}.*row 7"):
            METRICS[name](returns)


def test_missing_weight_or_rf_names_its_row() -> None:
    returns, broken = random_returns(100), series(np.ones(100))
    broken.iloc[3] = math.nan
    with pytest.raises(ValueError, match=r"weights is missing .*row 3"):
        sharpe(returns, rf=RF, periods_per_year=A, weights=broken)
    with pytest.raises(ValueError, match=r"rf is missing .*row 3"):
        sharpe(returns, rf=broken * RF, periods_per_year=A)


def test_input_is_not_changed() -> None:
    returns = random_returns(100)
    before = returns.copy()
    for metric in METRICS.values():
        metric(returns)
    pd.testing.assert_series_equal(returns, before)


# ---------- Confidence interval ----------


def test_interval_matches_the_bootstrap_of_arch() -> None:
    """Another implementation with its own random numbers, so equal only up to sampling error."""
    from arch.bootstrap import StationaryBootstrap, optimal_block_length

    noise = np.random.default_rng(5).normal(0.0005, 0.01, 500)
    for t in range(1, 500):
        noise[t] += 0.5 * noise[t - 1]
    returns = series(noise)
    excess = noise - (1.02 ** (1 / A) - 1)
    length = float(np.clip(optimal_block_length(excess)["stationary"].iloc[0], 5, 50))
    other = StationaryBootstrap(length, excess, seed=9).apply(
        lambda x: x.mean() / x.std(ddof=1) * math.sqrt(A), 4_000
    )
    interval = sharpe_interval(returns, rf=RF, periods_per_year=A, seed=42, rounds=10_000)
    assert (interval.rounds_used, interval.rounds) == (10_000, 10_000)
    np.testing.assert_allclose(
        [interval.low, interval.high], np.quantile(other, [0.025, 0.975]), atol=0.15
    )


def test_interval_is_repeatable() -> None:
    returns = random_returns(60)
    options = {"rf": RF, "periods_per_year": A, "rounds": 500}
    first = sharpe_interval(returns, seed=42, **options)
    assert first == sharpe_interval(returns, seed=42, **options)
    assert first != sharpe_interval(returns, seed=43, **options)
    assert first.low < sharpe(returns, rf=RF, periods_per_year=A) < first.high


def test_interval_is_the_same_on_every_machine() -> None:
    """The reference series of spec 12 with the default 10,000 rounds. Recorded from this code."""
    returns = pd.Series([0.001 + 0.01 * math.sin(t) for t in range(1, 101)])
    interval = sharpe_interval(returns, rf=RF, periods_per_year=A, seed=42)
    assert interval.rounds == interval.rounds_used == 10_000
    assert interval.low == pytest.approx(0.4929335935622206, rel=1e-9)
    assert interval.high == pytest.approx(3.5874954129906502, rel=1e-9)


def mostly_cash(days_held: int) -> tuple[pd.Series, pd.Series]:
    """A strategy that is invested for one stretch of days out of 300."""
    weights = series(np.zeros(300))
    weights.iloc[100 : 100 + days_held] = 1.0
    return random_returns(300) * weights, weights


@pytest.mark.parametrize(("days_held", "has_interval"), [(40, True), (3, False)])
def test_rounds_without_a_sharpe_ratio(days_held: int, has_interval: bool) -> None:
    returns, weights = mostly_cash(days_held)
    interval = sharpe_interval(
        returns, rf=RF, periods_per_year=A, weights=weights, seed=1, rounds=2_000
    )
    skipped = 1 - interval.rounds_used / interval.rounds
    assert interval.rounds == 2_000
    if has_interval:
        assert 0 < skipped <= 0.05
        assert interval.low < interval.high
    else:
        assert 0.05 < skipped < 1
        assert (interval.low, interval.high) == (None, None)


@pytest.mark.parametrize(("skipped", "has_interval"), [(5, True), (6, False)])
def test_the_limit_is_more_than_5_percent(
    skipped: int, has_interval: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    good, flat = np.arange(60), np.zeros(60, dtype=int)
    rows = np.array([flat] * skipped + [good] * (100 - skipped))
    monkeypatch.setattr("quanttouchstone.metrics.stationary_bootstrap", lambda *a, **k: [rows])
    returns = random_returns(60)
    interval = sharpe_interval(returns, rf=RF, periods_per_year=A, seed=1, rounds=100)
    assert interval.rounds_used == 100 - skipped
    assert (interval.low is not None) == has_interval
    if has_interval:
        assert interval.low == pytest.approx(sharpe(returns, rf=RF, periods_per_year=A))


# ---------- Rules that always hold ----------

return_lists = st.lists(st.floats(-1, 1), min_size=60, max_size=120)


@given(return_lists)
def test_drawdown_and_tail_rules(values: list[float]) -> None:
    returns = series(values)
    assert -1 <= max_drawdown(returns) <= 0
    assert 0 <= value_at_risk(returns) <= conditional_value_at_risk(returns)
    for metric in METRICS.values():
        result = metric(returns)
        assert result is None or math.isfinite(result)


@settings(deadline=None)  # the first example loads arch
@given(seed=st.integers(0, 10_000), factor=st.floats(1e-3, 1e3))
def test_price_scale_does_not_matter(seed: int, factor: float) -> None:
    prices = 50 * (1 + random_returns(80, seed)).cumprod()
    returns = prices.pct_change().iloc[1:]
    scaled = (prices * factor).pct_change().iloc[1:]
    for name, metric in METRICS.items():
        assert metric(scaled) == pytest.approx(metric(returns), rel=1e-8, abs=1e-12), name
    options = {"rf": RF, "periods_per_year": A, "seed": seed, "rounds": 20}
    one, two = sharpe_interval(returns, **options), sharpe_interval(scaled, **options)
    assert (one.low, one.high) == pytest.approx((two.low, two.high), rel=1e-8, abs=1e-12)


# ---------- Demo data ----------


@pytest.fixture(scope="module")
def demo() -> DemoData:
    return build_demo_data()


@pytest.mark.parametrize("symbol", [*(f"DM{n:02d}" for n in range(1, 61)), "DMCOIN"])
def test_demo_assets(demo: DemoData, symbol: str) -> None:
    rows = demo.prices_daily[demo.prices_daily["symbol"] == symbol].set_index("date")
    returns = rows["adj_close"].astype("float64").pct_change().iloc[1:]
    a = 365 if symbol == "DMCOIN" else 252
    assert len(returns) == (2_115 if symbol == "DMCOIN" else 1_511)
    expected = loop_metrics(returns.tolist(), [RF] * len(returns), a)
    for name, metric in METRICS.items():
        assert metric(returns, RF, a) == pytest.approx(expected[name], rel=1e-9), name
    interval = sharpe_interval(returns, rf=RF, periods_per_year=a, seed=42, rounds=200)
    assert interval.rounds_used == 200
    assert interval.low < expected["sharpe"] < interval.high

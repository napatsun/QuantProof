"""PSR, SR0, DSR and the Sharpe ratio that G3 asks for (spec 07, sections 7 and 9.3; 12)."""

import math
from dataclasses import replace
from statistics import NormalDist
from typing import Any

import numpy as np
import pandas as pd
import pytest
from hypothesis import given
from hypothesis import strategies as st
from quanttouchstone.audit.deflated_sharpe import (
    deflated_sharpe,
    expected_best_sharpe,
    family_deflated_sharpe,
    probabilistic_sharpe,
    sharpe_required,
)
from quanttouchstone.backtest import BTC_COSTS, US_COSTS
from quanttouchstone.backtest.configs import Config
from quanttouchstone.backtest.trials import MemoryLedger, record_trials
from quanttouchstone.backtest.validation import Market, evaluate
from quanttouchstone.montecarlo.markets import simulate_market

NORMAL = NormalDist()
SHAPE: dict[str, Any] = {"n_obs": 1250, "skewness": -0.5, "kurtosis": 5}


def close(value: float) -> Any:
    return pytest.approx(value, rel=1e-6)


def noise(days: int = 300, seed: int = 1, mean: float = 0.0005) -> pd.Series:
    return pd.Series(np.random.default_rng(seed).normal(mean, 0.01, days))


def loop_moments(values: list[float]) -> tuple[float, float, float]:
    """Sharpe ratio per period (ddof 1), skewness and kurtosis (both divide by n)."""
    n = len(values)
    mean = math.fsum(values) / n
    second, third, fourth = (math.fsum((x - mean) ** k for x in values) for k in (2, 3, 4))
    deviation = math.sqrt(second / n)
    return (
        mean / math.sqrt(second / (n - 1)),
        third / n / deviation**3,
        fourth / n / deviation**4,
    )


# ---------- Reference values ----------


def test_reference_values() -> None:
    assert probabilistic_sharpe(0.1, 0, **SHAPE) == close(0.9997011)
    best = expected_best_sharpe(0.0009, 100)
    assert best == close(0.0759181)
    assert probabilistic_sharpe(0.1, best, **SHAPE) == close(0.7957810)
    required = sharpe_required(best, **SHAPE)
    assert required == close(0.1242311464)
    assert required * math.sqrt(252) == close(1.972108311)


def test_front_page_example() -> None:
    returns = np.random.default_rng(42).normal(0, 0.01, (1250, 1000))
    sharpes = returns.mean(axis=0) / returns.std(axis=0, ddof=1)
    best = int(sharpes.argmax())
    result = deflated_sharpe(
        pd.Series(returns[:, best]), sharpes.tolist(), n_trials=1000, periods_per_year=252
    )
    assert result.sharpe == close(1.766822)
    assert result.dsr == close(0.717112)
    assert result.sharpe_required == close(2.250758)
    unadjusted = deflated_sharpe(
        pd.Series(returns[:, best]), [sharpes[best]], n_trials=1, periods_per_year=252
    )
    assert unadjusted.dsr is not None
    assert 1 - unadjusted.dsr == pytest.approx(0.000044, abs=5e-7)


# ---------- Against a loop ----------


def test_same_as_a_loop() -> None:
    group = [noise(seed=seed, mean=seed * 1e-4) for seed in range(12)]
    moments = [loop_moments(series.tolist()) for series in group]
    sharpes = [ratio for ratio, _, _ in moments]
    ratio, skewness, kurtosis = moments[7]
    mean = math.fsum(sharpes) / 12
    variance = math.fsum((x - mean) ** 2 for x in sharpes) / 11
    gamma = 0.5772156649
    best = math.sqrt(variance) * (
        (1 - gamma) * NORMAL.inv_cdf(1 - 1 / 15) + gamma * NORMAL.inv_cdf(1 - 1 / (15 * math.e))
    )
    error = math.sqrt((1 - skewness * ratio + (kurtosis - 1) / 4 * ratio**2) / 299)

    result = deflated_sharpe(group[7], [*sharpes, None], n_trials=15, periods_per_year=365)
    assert result.dsr == pytest.approx(NORMAL.cdf((ratio - best) / error))
    assert result.sharpe == pytest.approx(ratio * math.sqrt(365))
    assert result.expected_best == pytest.approx(best * math.sqrt(365))
    assert (result.skewness, result.kurtosis) == pytest.approx((skewness, kurtosis))
    assert (result.variance, result.variance_source) == (pytest.approx(variance), "trials")
    assert (result.n_trials, result.trials_without_sharpe, result.n_obs) == (15, 3, 300)
    assert result.warnings == ("EXTERNAL_TRIALS_WITHOUT_SHARPE",)


# ---------- Rules that always hold ----------


@given(
    sharpe=st.floats(-0.5, 0.5),
    variance=st.floats(0, 0.1),
    trials=st.lists(st.integers(1, 10**9), min_size=2, max_size=2),
)
def test_more_trials_never_raise_the_dsr(sharpe: float, variance: float, trials: list[int]) -> None:
    few, many = (
        probabilistic_sharpe(sharpe, expected_best_sharpe(variance, n), **SHAPE)
        for n in sorted(trials)
    )
    assert few is not None and many is not None
    assert 0 <= many <= few <= 1


def test_one_trial_has_nothing_to_beat() -> None:
    assert expected_best_sharpe(0.0009, 1) == 0
    result = deflated_sharpe(noise(), [0.05], n_trials=1, periods_per_year=252)
    assert result.expected_best == 0
    assert result.warnings == ()


@given(
    trials=st.integers(1, 10**6),
    variance=st.floats(1e-6, 0.05),
    n_obs=st.integers(60, 5000),
    skewness=st.floats(-6, 6),
    extra=st.floats(0.01, 20),
)
def test_the_required_sharpe_has_a_dsr_of_095(
    trials: int, variance: float, n_obs: int, skewness: float, extra: float
) -> None:
    """For every kurtosis that `n_obs` returns can have, which is below `n_obs`."""
    shape: dict[str, Any] = {
        "n_obs": n_obs,
        "skewness": skewness,
        "kurtosis": min(skewness**2 + 1 + extra, n_obs - 1),
    }
    best = expected_best_sharpe(variance, trials)
    required = sharpe_required(best, **shape)
    assert required is not None
    assert required > best
    assert probabilistic_sharpe(required, best, **shape) == pytest.approx(0.95, abs=1e-6)
    lower = probabilistic_sharpe(best + (required - best) * 0.99, best, **shape)
    assert lower is not None and lower < 0.95


def test_the_required_sharpe_of_a_run_has_a_dsr_of_095() -> None:
    result = deflated_sharpe(noise(), [0.01, 0.05, -0.02], n_trials=40, periods_per_year=252)
    assert result.sharpe_required is not None and result.expected_best is not None
    assert result.skewness is not None and result.kurtosis is not None
    scale = math.sqrt(252)
    again = probabilistic_sharpe(
        result.sharpe_required / scale,
        result.expected_best / scale,
        n_obs=result.n_obs,
        skewness=result.skewness,
        kurtosis=result.kurtosis,
    )
    assert again == pytest.approx(0.95, abs=1e-6)


def test_no_sharpe_is_enough_for_a_kurtosis_far_above_the_number_of_returns() -> None:
    assert sharpe_required(0.1, n_obs=60, skewness=0, kurtosis=500) is None
    assert sharpe_required(0.1, n_obs=60, skewness=10, kurtosis=500) is None


@pytest.mark.parametrize("skewness", [0, 2.8e-163, 1e-300, 1e-12, -1e-12])
def test_the_required_sharpe_with_almost_no_skewness(skewness: float) -> None:
    """Regression: the peak of the score is then so far away that its square overflows."""
    required = sharpe_required(0, n_obs=60, skewness=skewness, kurtosis=2)
    assert required == pytest.approx(sharpe_required(0, n_obs=60, skewness=0, kurtosis=2))
    assert required is not None
    again = probabilistic_sharpe(required, 0, n_obs=60, skewness=skewness, kurtosis=2)
    assert again == pytest.approx(0.95, abs=1e-6)


# ---------- Edges ----------


@pytest.mark.parametrize("sharpes", [[], [0.03], [0.03, None], [0.03, 0.03, 0.03]])
def test_one_over_t_stands_in_for_the_variance(sharpes: list[float | None]) -> None:
    """Fewer than 2 Sharpe ratios, or equal ones."""
    result = deflated_sharpe(noise(), sharpes, n_trials=20, periods_per_year=252)
    assert (result.variance, result.variance_source) == (1 / 300, "one_over_t")
    assert result.expected_best == pytest.approx(expected_best_sharpe(1 / 300, 20) * 252**0.5)
    assert result.warnings == ("EXTERNAL_TRIALS_WITHOUT_SHARPE",)


def test_trials_of_the_system_without_a_sharpe_give_no_warning() -> None:
    result = deflated_sharpe(noise(), [0.03, 0.01, None], n_trials=3, periods_per_year=252)
    assert (result.trials_without_sharpe, result.warnings) == (1, ())


@pytest.mark.parametrize(
    ("returns", "reason", "sharpe"),
    [
        (noise(59), "TOO_FEW_RETURNS", None),
        (noise(0), "TOO_FEW_RETURNS", None),
        (pd.Series(np.full(300, 0.001)), "ZERO_DEVIATION", None),
    ],
)
def test_no_dsr_without_a_sharpe(returns: pd.Series, reason: str, sharpe: None) -> None:
    result = deflated_sharpe(returns, [None], n_trials=5, periods_per_year=252)
    assert (result.dsr, result.reason, result.sharpe) == (None, reason, sharpe)
    assert (result.sharpe_required, result.expected_best, result.variance) == (None, None, None)


def test_60_returns_are_enough() -> None:
    assert deflated_sharpe(noise(60), [0.1], n_trials=1, periods_per_year=252).dsr is not None


def test_no_dsr_if_the_term_under_the_root_is_not_above_0() -> None:
    """Two values only: kurtosis is skewness**2 + 1, and the term is 0 at 2 / skewness."""
    assert probabilistic_sharpe(1, 0, n_obs=100, skewness=2, kurtosis=5) is None
    assert probabilistic_sharpe(1, 0, n_obs=100, skewness=3, kurtosis=5) is None

    # 80 low and 20 high values: skewness 1.5, so the Sharpe ratio has to be 4 / 3.
    shape = np.repeat([-0.5, 2.0], [80, 20])
    deviation = shape.std(ddof=1)
    returns = pd.Series(0.01 * (shape + 4 / 3 * deviation))
    result = deflated_sharpe(returns, [4 / 3], n_trials=1, periods_per_year=252)
    assert (result.dsr, result.reason) == (None, "NO_STANDARD_ERROR")
    assert result.sharpe == pytest.approx(4 / 3 * 252**0.5)
    assert result.sharpe_required is None


@pytest.mark.parametrize(
    ("call", "message"),
    [
        (lambda: expected_best_sharpe(-1, 5), "variance"),
        (lambda: expected_best_sharpe(math.nan, 5), "variance"),
        (lambda: expected_best_sharpe(1, 0), "trials"),
        (lambda: sharpe_required(-0.1, **SHAPE), "benchmark"),
        (lambda: sharpe_required(0.1, probability=0.5, **SHAPE), "probability"),
        (lambda: sharpe_required(0.1, n_obs=99, skewness=2, kurtosis=4), "kurtosis"),
        (lambda: probabilistic_sharpe(0.1, 0, n_obs=1, skewness=0, kurtosis=3), "n_obs"),
        (lambda: deflated_sharpe(noise(), [0, 1], n_trials=1, periods_per_year=252), "n_trials"),
        (lambda: deflated_sharpe(noise(), [], n_trials=0, periods_per_year=252), "n_trials"),
        (
            lambda: deflated_sharpe(noise(), [math.nan], n_trials=1, periods_per_year=252),
            "trial_sharpes",
        ),
    ],
)
def test_wrong_input(call: Any, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        call()


# ---------- With the trials of a family ----------


@pytest.fixture(scope="module")
def data() -> Market:
    prices = simulate_market(
        "gbm", days=700, seed=5, volatility=0.16, mean_return=0.05, periods_per_year=252
    )
    return Market(1, "SIM", "USD", 252, prices)


def config(data: Market, fast: int = 10, slow: int = 50, **changes: Any) -> Config:
    values: dict[str, Any] = {
        "strategy": "sma_cross",
        "params": {"fast": fast, "slow": slow},
        "instrument_ids": (data.instrument_id,),
        "start": data.prices.index[-400],
        "end": data.prices.index[-1],
        "costs": US_COSTS,
        "rf": 0.02,
    }
    return Config(**(values | changes))


def test_every_trial_of_the_family_counts(data: Market) -> None:
    """Also those with another window, other costs or another instrument, and all external ones."""
    other = replace(data, instrument_id=2, symbol="BTC", periods_per_year=365)
    base = config(data)
    first = [
        base,
        config(data, 5, 30),
        replace(base, costs=BTC_COSTS),
        replace(base, start=data.prices.index[-200]),
        replace(base, start=data.prices.index[-40]),  # too short for a Sharpe ratio
    ]
    second = [config(other, 20, 80)]
    ledger = MemoryLedger(external_trials=4)
    record_trials(ledger, first, data)
    record_trials(ledger, second, other)

    result = family_deflated_sharpe(base, ledger, {1: data, 2: other})
    sharpes = [evaluate(item, data).sharpe_per_period for item in first]
    sharpes.append(evaluate(second[0], other).sharpe_per_period)
    expected = deflated_sharpe(
        evaluate(base, data).backtest.excess_returns, sharpes, n_trials=10, periods_per_year=252
    )
    assert result == expected
    assert (result.n_trials, result.trials_without_sharpe) == (10, 5)
    assert result.warnings == ("EXTERNAL_TRIALS_WITHOUT_SHARPE",)
    assert result.sharpe == pytest.approx(evaluate(base, data).backtest.metrics.sharpe)


def test_uses_the_data_of_now_and_keeps_n(data: Market) -> None:
    """A -> B -> A: the values are those of A, although the rows of B are the latest."""
    prices = data.prices.copy()
    prices.iloc[:-10, prices.columns.get_loc("adj_close")] *= 0.97
    changed = replace(data, prices=prices)
    base = config(data)
    ledger = MemoryLedger()
    record_trials(ledger, [base, config(data, 5, 30), config(data, 20, 80)], data)

    before = family_deflated_sharpe(base, ledger, {1: data})
    between = family_deflated_sharpe(base, ledger, {1: changed})
    after = family_deflated_sharpe(base, ledger, {1: data})
    assert before == after != between
    assert (between.n_trials, len(ledger.rows)) == (3, 6)


def test_only_external_trials_besides_the_run(data: Market) -> None:
    ledger = MemoryLedger(external_trials=99)
    record_trials(ledger, [config(data)], data)
    result = family_deflated_sharpe(config(data), ledger, {1: data})
    assert (result.n_trials, result.variance) == (100, 1 / 399)
    assert (result.variance_source, result.warnings) == (
        "one_over_t",
        ("EXTERNAL_TRIALS_WITHOUT_SHARPE",),
    )


def test_the_run_must_be_a_trial(data: Market) -> None:
    ledger = MemoryLedger(external_trials=3)
    with pytest.raises(ValueError, match="must contain the config"):
        family_deflated_sharpe(config(data), ledger, {1: data})
    assert ledger.rows == ()

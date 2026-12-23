"""Backtest of one asset (spec 07, sections 1 and 2).

The checks recalculate every day with a plain loop, without the helpers of the package.
"""

import math
from typing import Any

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from quanttouchstone import metrics
from quanttouchstone.backtest import (
    BTC_COSTS,
    THAI_COSTS,
    US_COSTS,
    Backtest,
    BacktestError,
    Costs,
    run_backtest,
)
from quanttouchstone.indicators import sma
from quanttouchstone.synthetic import DemoData, build_demo_data

TEN_BPS = Costs(commission_bps=5, slippage_bps=5)
FREE = Costs(commission_bps=0, slippage_bps=0)
DAILY_RF = 1.0001**252 - 1  # 0.0001 per day
EMPTY = float("nan")

COMPANIES = [f"DM{number:02d}" for number in range(1, 61)]


def bars(opens: list[float], closes: list[float], adjusted: list[float] | None = None) -> Any:
    return pd.DataFrame(
        {"open": opens, "close": closes, "adj_close": closes if adjusted is None else adjusted},
        index=pd.bdate_range("2024-01-01", periods=len(opens)),
    )


def run(prices: pd.DataFrame, signals: Any, **changes: Any) -> Backtest:
    if not isinstance(signals, pd.Series):
        signals = pd.Series(signals, index=prices.index, dtype=float)
    options: dict[str, Any] = {
        "symbol": "TEST",
        "currency": "USD",
        "periods_per_year": 252,
        "costs": TEN_BPS,
        "rf": DAILY_RF,
    }
    return run_backtest(prices, signals, **(options | changes))


def random_market(size: int, seed: int) -> tuple[pd.DataFrame, pd.Series]:
    """Prices with dividends or splits in them, and signals with a warm-up."""
    random = np.random.default_rng(seed)
    closes = 50 * np.exp(np.cumsum(random.normal(0, 0.02, size)))
    opens = closes * np.exp(random.normal(0, 0.01, size))
    adjusted = closes * np.cumprod(random.choice([1, 1, 1, 1.01], size))
    prices = bars(list(opens), list(closes), list(adjusted))
    signals = pd.Series(random.integers(0, 2, size), index=prices.index, dtype=float)
    signals.iloc[: random.integers(0, size)] = EMPTY
    return prices, signals


def loop(prices: pd.DataFrame, signals: pd.Series, bps: float, rf: list[float], a: int) -> Any:
    opens = [o * j / c for o, c, j in prices[["open", "close", "adj_close"]].to_numpy()]
    closes = [float(value) for value in prices["adj_close"]]
    value, held = 1.0, 0.0
    equity, weights, returns, excess, costs = [1.0], [0.0], [], [], []
    for t in range(1, len(opens)):
        start = value
        signal = float(signals.iloc[t - 1])
        target = 0.0 if math.isnan(signal) else signal
        cost = abs(target - held) * bps / 10_000
        value *= 1 + held * (opens[t] / closes[t - 1] - 1)
        value *= 1 - cost
        value *= 1 + target * (closes[t] / opens[t] - 1)
        if t == len(opens) - 1:
            value *= 1 - target * bps / 10_000
            cost += target * bps / 10_000
        returns.append(value / start - 1)
        excess.append(returns[-1] - held * ((1 + rf[t - 1]) ** (1 / a) - 1))
        costs.append(cost)
        equity.append(value)
        weights.append(target)
        held = target
    return equity, weights, returns, excess, costs


def assert_matches_loop(
    result: Backtest, prices: pd.DataFrame, signals: pd.Series, bps: float, a: int = 252
) -> None:
    expected = loop(prices, signals, bps, list(result.rf), a)
    columns = (result.equity, result.weights, result.returns, result.excess_returns, result.costs)
    for actual, values in zip(columns, expected, strict=True):
        np.testing.assert_allclose(actual.to_numpy(), values, rtol=1e-10, atol=1e-13)
    traded = math.prod(1 + trade.net_return for trade in result.trades)
    assert traded == pytest.approx(result.equity.iloc[-1], rel=1e-10)


@pytest.fixture(scope="module")
def demo() -> DemoData:
    return build_demo_data()


def demo_prices(demo: DemoData, symbol: str) -> pd.DataFrame:
    table = demo.prices_daily
    return table[table["symbol"] == symbol].set_index("date")


# Reference values of spec 12, section 2. Never change these to make a test pass.


def test_reference_buy_and_hold() -> None:
    result = run(bars([100, 101, 103, 102], [100, 102, 101, 105]), [1, 1, 1, 1])
    assert result.equity.iloc[-1] == pytest.approx(1.0375258, rel=1e-6)
    assert result.equity.iloc[-1] / 0.999 == pytest.approx(1.0385644, rel=1e-6)


def test_reference_in_out_in() -> None:
    prices = bars([100, 101, 103, 102, 104, 103], [100, 102, 101, 105, 103, 106])
    result = run(prices, [1, 1, 0, 0, 1, EMPTY])
    assert list(result.weights) == [0, 1, 1, 0, 0, 1]
    equity = [1, 1.0088910891, 0.9990000000, 1.0078821980, 1.0078821980, 1.0351645515]
    excess = [0.0088910891, -0.0099039216, 0.0087910891, 0, 0.0270689903]
    assert list(result.equity) == pytest.approx(equity, rel=1e-9)
    assert list(result.excess_returns) == pytest.approx(excess, rel=1e-6, abs=1e-12)

    # Everything else of the same example, worked out by hand.
    assert list(result.previous_weights) == [0, 1, 1, 0, 0]
    assert list(result.costs) == pytest.approx([0.001, 0, 0.001, 0, 0.002])
    first, second = result.trades
    days = prices.index
    assert (first.entry_date, first.entry_price) == (days[1], 101)
    assert (first.exit_date, first.exit_price, first.closed_at_end) == (days[3], 102, False)
    assert first.net_return == pytest.approx(102 / 101 * 0.999**2 - 1)
    assert (second.entry_date, second.entry_price) == (days[5], 103)
    assert (second.exit_date, second.exit_price, second.closed_at_end) == (days[5], 106, True)
    assert second.net_return == pytest.approx(106 / 103 * 0.999**2 - 1)


# Against the loop


@settings(deadline=None)
@given(
    size=st.integers(2, 90),
    seed=st.integers(0, 2**32 - 1),
    commission=st.floats(0, 100),
    slippage=st.floats(0, 100),
)
def test_matches_the_loop(size: int, seed: int, commission: float, slippage: float) -> None:
    prices, signals = random_market(size, seed)
    result = run(prices, signals, costs=Costs(commission, slippage))
    assert_matches_loop(result, prices, signals, commission + slippage)
    assert set(result.weights) <= {0.0, 1.0}


def test_demo_companies_and_coin_match_the_loop(demo: DemoData) -> None:
    for symbol in [*COMPANIES, "DMGOLD", "DMSILVER", "DMCOIN"]:
        a, costs = (365, BTC_COSTS) if symbol == "DMCOIN" else (252, US_COSTS)
        prices = demo_prices(demo, symbol)
        fast, slow = sma(prices["adj_close"], 20), sma(prices["adj_close"], 100)
        signals = (fast > slow).astype(float).where(slow.notna())
        result = run(prices, signals, symbol=symbol, periods_per_year=a, costs=costs, rf=0.02)
        assert_matches_loop(result, prices, signals, costs.per_side * 10_000, a)
        assert len(result.trades) > 1

        # Metrics: from this result, with the weight held into each day.
        excess = result.excess_returns.to_numpy()
        ratio = excess.mean() / excess.std(ddof=1) * math.sqrt(a)
        assert result.metrics.sharpe == pytest.approx(ratio, rel=1e-10)
        growth = result.equity.iloc[-1] ** (a / (len(prices) - 1)) - 1
        assert result.metrics.cagr == pytest.approx(growth, rel=1e-10)


def test_metrics_get_the_weight_of_the_day_before() -> None:
    prices, _ = random_market(120, seed=5)
    signals = pd.Series(np.arange(120) // 7 % 2, index=prices.index)
    result = run(prices, signals, rf=0.10)
    shifted = result.weights.shift(1).iloc[1:]
    assert list(result.previous_weights) == list(shifted)
    options: dict[str, Any] = {"rf": 0.10, "periods_per_year": 252}
    returns, actual = result.returns, result.metrics
    assert actual.sharpe == metrics.sharpe(returns, weights=shifted, **options)
    assert actual.sharpe != metrics.sharpe(returns, weights=result.weights.iloc[1:], **options)
    assert actual.sortino == metrics.sortino(returns, weights=shifted, **options)
    assert actual.volatility == metrics.volatility(returns, periods_per_year=252)
    assert actual.calmar == metrics.calmar(returns, periods_per_year=252)
    assert actual.max_drawdown == metrics.max_drawdown(returns)
    assert actual.value_at_risk == metrics.value_at_risk(returns)
    assert actual.conditional_value_at_risk == metrics.conditional_value_at_risk(returns)


# Rules that always hold


def assert_same_until(day: int, first: Backtest, second: Backtest) -> None:
    """Every daily series is the same up to and including row `day` of the prices."""
    for name in ("equity", "weights"):
        left, right = getattr(first, name), getattr(second, name)
        pd.testing.assert_series_equal(left.iloc[: day + 1], right.iloc[: day + 1])
    for name in ("returns", "previous_weights", "rf", "excess_returns", "costs"):
        left, right = getattr(first, name), getattr(second, name)
        pd.testing.assert_series_equal(left.iloc[:day], right.iloc[:day])


@settings(deadline=None)
@given(size=st.integers(4, 90), seed=st.integers(0, 2**32 - 1), data=st.data())
def test_does_not_see_the_future(size: int, seed: int, data: st.DataObject) -> None:
    """The signals are made from the prices, as a strategy does."""

    def crossing(prices: pd.DataFrame) -> pd.Series:
        slow = sma(prices["adj_close"], 3)
        return (prices["adj_close"] > slow).astype(float).where(slow.notna())

    prices, _ = random_market(size, seed)
    day = data.draw(st.integers(2, size - 2))
    signals = crossing(prices)
    full = run(prices, signals)

    changed = prices.copy()
    factors = np.random.default_rng(seed + 1).uniform(0.5, 2, (size - day - 1, 3))
    changed.iloc[day + 1 :] *= factors
    pd.testing.assert_series_equal(crossing(changed).iloc[: day + 1], signals.iloc[: day + 1])
    assert_same_until(day, full, run(changed, crossing(changed)))

    # The last day left is sold at its close, so only the days before it are the same.
    cut = prices.iloc[: day + 1]
    pd.testing.assert_series_equal(crossing(cut), signals.iloc[: day + 1])
    assert_same_until(day - 1, full, run(cut, crossing(cut)))


@settings(deadline=None)
@given(
    size=st.integers(2, 90),
    seed=st.integers(0, 2**32 - 1),
    bps=st.floats(0, 500),
    more=st.floats(0, 500),
)
def test_higher_costs_never_help(size: int, seed: int, bps: float, more: float) -> None:
    prices, signals = random_market(size, seed)
    cheap = run(prices, signals, costs=Costs(bps, 0)).equity.iloc[-1]
    dear = run(prices, signals, costs=Costs(bps, more)).equity.iloc[-1]
    assert dear <= cheap * (1 + 1e-12)


@settings(deadline=None)
@given(size=st.integers(2, 90), seed=st.integers(0, 2**32 - 1), factor=st.floats(1e-3, 1e3))
def test_the_price_unit_does_not_matter(size: int, seed: int, factor: float) -> None:
    prices, signals = random_market(size, seed)
    one, other = run(prices, signals), run(prices * factor, signals)
    for name in ("equity", "weights", "returns", "excess_returns", "costs"):
        left, right = getattr(one, name), getattr(other, name)
        np.testing.assert_allclose(left, right, rtol=1e-9, atol=1e-12)
    for name, value in vars(one.metrics).items():
        scaled = getattr(other.metrics, name)
        assert scaled is value is None or scaled == pytest.approx(value, rel=1e-6, abs=1e-9)


def test_holding_for_free_earns_the_adjusted_close(demo: DemoData) -> None:
    payers = set(demo.corporate_events.query("type == 'ex_dividend'")["symbol"])
    assert len(payers) == 36
    for symbol in COMPANIES:
        prices = demo_prices(demo, symbol)
        result = run(prices, [1] * len(prices), costs=FREE, rf=0.02)
        bought = prices["open"].iloc[1] * prices["adj_close"].iloc[1] / prices["close"].iloc[1]
        expected = prices["adj_close"].iloc[1:] / bought
        np.testing.assert_allclose(result.equity.iloc[1:], expected, rtol=1e-10)
        if symbol in payers:  # dividends are part of the result
            price_only = prices["close"].iloc[-1] / prices["open"].iloc[1]
            assert result.equity.iloc[-1] > price_only


def test_input_is_not_changed() -> None:
    prices, signals = random_market(30, seed=8)
    prices_before, signals_before = prices.copy(), signals.copy()
    run(prices, signals)
    pd.testing.assert_frame_equal(prices, prices_before)
    pd.testing.assert_series_equal(signals, signals_before)


# Edges


@pytest.mark.parametrize("signal", [0.0, EMPTY])
def test_never_in_the_market(signal: float) -> None:
    prices, _ = random_market(80, seed=1)
    result = run(prices, [signal] * 80)
    assert (result.equity == 1).all()
    assert (result.costs == 0).all()
    assert (result.excess_returns == 0).all()
    assert result.trades == ()
    assert result.metrics.sharpe is None
    assert (result.metrics.cagr, result.metrics.max_drawdown) == (0, 0)


def test_entry_on_the_last_day_pays_both_sides() -> None:
    result = run(bars([100, 100, 100], [100, 100, 110]), [0, 1, 0])
    assert result.equity.iloc[-1] == pytest.approx(0.999 * 1.1 * 0.999)
    assert result.costs.iloc[-1] == pytest.approx(0.002)
    (trade,) = result.trades
    assert trade.entry_date == trade.exit_date == result.equity.index[-1]
    assert trade.closed_at_end


def test_exit_at_the_last_open_pays_once() -> None:
    result = run(bars([100, 100, 105], [100, 100, 50]), [1, 0, 0])
    assert result.equity.iloc[-1] == pytest.approx(0.999 * 1.05 * 0.999)
    assert not result.trades[0].closed_at_end


def test_the_last_signal_is_not_traded() -> None:
    prices = bars([100, 101, 102], [100, 101, 102])
    results = [run(prices, [1, 0, last]) for last in (0, 1, EMPTY)]
    assert results[0].trades == results[1].trades == results[2].trades
    assert results[0].metrics == results[1].metrics == results[2].metrics


def test_adjusted_open() -> None:
    # The adjusted prices of day 1 are half of the prices of that day.
    result = run(bars([10, 100, 60], [10, 120, 66], [5, 60, 66]), [1, 1, 1], costs=FREE)
    assert result.trades[0].entry_price == 50
    assert result.equity.iloc[-1] == pytest.approx(66 / 50)


@pytest.mark.parametrize("bad", [-1.0, 0.5, 2.0, float("inf")])
def test_signal_that_is_not_0_or_1(bad: float) -> None:
    prices, _ = random_market(4, seed=1)
    with pytest.raises(ValueError, match=r"0 or 1.*row 2"):
        run(prices, [1, 1, bad, 1])
    with pytest.raises(ValueError, match="0 or 1"):  # also where it is not traded
        run(prices, [1, 1, 1, bad])


def test_empty_signal_after_the_warm_up() -> None:
    prices, _ = random_market(5, seed=1)
    assert list(run(prices, [EMPTY, EMPTY, 1, 1, 1]).weights) == [0, 0, 0, 1, 1]
    with pytest.raises(ValueError, match=r"0 or 1.*row 2"):
        run(prices, [EMPTY, 1, EMPTY, 1, 1])


def test_days_that_do_not_match() -> None:
    prices, signals = random_market(10, seed=1)
    for wrong in (signals.iloc[1:], signals.iloc[::-1], signals.shift(1, freq="D")):
        with pytest.raises(ValueError, match="same days"):
            run(prices, wrong)
    with pytest.raises(TypeError, match="pandas Series"):
        run_backtest(
            prices,
            [1] * 10,
            symbol="TEST",
            currency="USD",
            periods_per_year=252,
            costs=US_COSTS,
            rf=0.02,
        )


@pytest.mark.parametrize("column", ["open", "close", "adj_close"])
@pytest.mark.parametrize("bad", [EMPTY, 0.0, -1.0, float("inf")])
def test_bad_price(column: str, bad: float) -> None:
    prices, signals = random_market(10, seed=1)
    prices.loc[prices.index[3], column] = bad
    with pytest.raises(ValueError, match=rf"^{column} .*row 3"):
        run(prices, signals)


def test_bad_price_table() -> None:
    prices, signals = random_market(10, seed=1)
    with pytest.raises(KeyError, match="adj_close"):
        run(prices.drop(columns="adj_close"), signals)
    with pytest.raises(TypeError, match="DataFrame"):
        run(prices["close"], signals)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="at least 2 days"):
        run(prices.iloc[:1], signals.iloc[:1])
    with pytest.raises(ValueError, match="ascending"):
        run(prices.iloc[::-1], signals.iloc[::-1])
    with pytest.raises(TypeError, match="must be dates"):
        run(prices.reset_index(drop=True), signals.reset_index(drop=True))
    with pytest.raises(TypeError, match="time zone"):
        run(prices.tz_localize("UTC"), signals.tz_localize("UTC"))
    with pytest.raises(ValueError, match="time of day"):
        run(prices.shift(1, freq="h"), signals.shift(1, freq="h"))


@pytest.mark.parametrize("symbol", ["DMIDX", "DMBOND"])
def test_series_without_a_real_open(symbol: str, demo: DemoData) -> None:
    prices = demo_prices(demo, symbol)
    with pytest.raises(ValueError, match=symbol):
        run(prices, [1] * len(prices), symbol=symbol)


# Costs


def test_default_costs() -> None:
    assert (US_COSTS.commission_bps, US_COSTS.slippage_bps) == (0, 5)
    assert (THAI_COSTS.commission_bps, THAI_COSTS.slippage_bps) == (17, 10)
    assert (BTC_COSTS.commission_bps, BTC_COSTS.slippage_bps) == (10, 5)
    assert THAI_COSTS.per_side == pytest.approx(0.0027)


@pytest.mark.parametrize("bad", [(-1, 0), (0, -1), (EMPTY, 0), (0, float("inf")), (5000, 5000)])
def test_bad_costs(bad: tuple[float, float]) -> None:
    with pytest.raises(ValueError, match="_bps"):
        Costs(*bad)


# Risk-free rate


@pytest.mark.parametrize("currency", ["USD", "THB"])
def test_rf_has_no_default(currency: str) -> None:
    prices, signals = random_market(10, seed=1)
    with pytest.raises(BacktestError, match=currency) as error:
        run(prices, signals, currency=currency, rf=None)
    assert error.value.code == "RF_REQUIRED"
    with pytest.raises(TypeError, match="rf"):
        run_backtest(  # type: ignore[call-arg]
            prices, signals, symbol="X", currency="USD", periods_per_year=252, costs=US_COSTS
        )


def test_rf_of_the_other_currency() -> None:
    prices, signals = random_market(10, seed=1)
    assert set(run(prices, signals, currency="THB", rf=0.015).rf) == {0.015}
    with pytest.raises(ValueError, match="USD only"):
        run(prices, signals, currency="THB", rf=pd.Series(0.04, index=prices.index))
    with pytest.raises(ValueError, match="USD or THB"):
        run(prices, signals, currency="EUR")


def test_rf_series_uses_the_latest_rate() -> None:
    prices = bars([100.0] * 8, [100.0] * 8)  # Monday 1 to Wednesday 10 January 2024
    rf = pd.Series(
        [0.05, 0.04, -0.001, 0.09],
        index=pd.to_datetime(["2023-12-29", "2024-01-03", "2024-01-08", "2024-01-11"]),
    )
    result = run(prices, [1] * 8, rf=rf)
    # A later rate is never used for an earlier day.
    assert list(result.rf) == [0.05, 0.04, 0.04, 0.04, -0.001, -0.001, -0.001]
    daily = (1 + 0.04) ** (1 / 252) - 1
    assert result.excess_returns.iloc[1] == pytest.approx(-daily)


def test_rf_missing_for_5_and_6_business_days() -> None:
    prices = bars([100.0] * 12, [100.0] * 12)  # from Monday 1 January 2024
    rf = pd.Series(0.04, index=prices.index)
    five = run(prices, [1] * 12, rf=rf.drop(prices.index[3:8]))
    assert (five.rf == 0.04).all()
    with pytest.raises(BacktestError, match="2024-01-11") as error:
        run(prices, [1] * 12, rf=rf.drop(prices.index[3:9]))
    assert error.value.code == "INSUFFICIENT_DATA"


def test_rf_at_weekends() -> None:
    """A coin has weekend days, which do not count as business days."""
    days = pd.date_range("2024-01-05", "2024-01-15")  # Friday to the Monday after next
    prices = pd.DataFrame({"open": 100.0, "close": 100.0, "adj_close": 100.0}, index=days)
    rf = pd.Series([0.04], index=days[:1])
    until_sunday = run(prices.iloc[:-1], [1] * 10, periods_per_year=365, rf=rf)
    assert (until_sunday.rf == 0.04).all()
    with pytest.raises(BacktestError, match="2024-01-15"):
        run(prices, [1] * 11, periods_per_year=365, rf=rf)


def test_rf_that_starts_too_late_or_is_bad() -> None:
    prices, signals = random_market(10, seed=1)
    rf = pd.Series(0.04, index=prices.index)
    run(prices, signals, rf=rf.iloc[1:])  # the first day has no return
    with pytest.raises(BacktestError) as error:
        run(prices, signals, rf=rf.iloc[2:])
    assert error.value.code == "INSUFFICIENT_DATA"
    with pytest.raises(ValueError, match="rf is missing"):
        run(prices, signals, rf=rf.where(rf.index != rf.index[4]))
    with pytest.raises(TypeError, match="must be dates"):
        run(prices, signals, rf=rf.reset_index(drop=True))
    with pytest.raises(ValueError, match="rf"):
        run(prices, signals, rf=EMPTY)

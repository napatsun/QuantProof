"""QuantTouchstone Sentiment Score (spec 06, section 8). Every price here is made up."""

import math
import pathlib

import numpy as np
import pandas as pd
import pytest
import quanttouchstone.indicators
import quanttouchstone.sentiment
from hypothesis import given, settings
from hypothesis import strategies as st
from quanttouchstone.sentiment import (
    COMPONENTS,
    percentile_rank,
    sentiment_band,
    sentiment_score,
)

NAN = math.nan

# First row with a component: rows its raw value needs, then 251 more to fill the rank window.
FIRST_ROW = {
    "safe_haven": 20 + 251,  # 20-day return
    "breadth": 49 + 251,  # EMA50
    "volatility": 20 + 49 + 251,  # 20 log returns, then SMA50
    "momentum": 124 + 251,  # SMA125
}

type Market = tuple[pd.Series, pd.Series, pd.DataFrame]


def market(rows: int, seed: int = 1, stocks: int = 6, decimals: int | None = None) -> Market:
    """Random prices. Rounded prices (`decimals`) repeat, so ranks contain ties."""
    noise = np.random.default_rng(seed).normal(0.0002, 0.012, (rows, stocks + 2))
    noise[:, 2:] += noise[:, :1]  # stocks follow the equity proxy
    prices = 100 * np.exp(np.cumsum(noise, axis=0))
    if decimals is not None:
        prices = prices.round(decimals)
    index = pd.bdate_range("2001-01-01", periods=rows)
    names = [f"TEST{i}" for i in range(stocks)]
    return (
        pd.Series(prices[:, 0], index=index),
        pd.Series(prices[:, 1], index=index),
        pd.DataFrame(prices[:, 2:], index=index, columns=names),
    )


def flat(rows: int, stocks: int = 3) -> Market:
    index = pd.bdate_range("2001-01-01", periods=rows)
    price = pd.Series(101.37, index=index)
    return price, price.copy(), pd.DataFrame({f"TEST{i}": price for i in range(stocks)})


# ---------- The formulas again, as loops that follow the text of the spec ----------


def loop_mean(x: list[float], t: int, n: int) -> float:
    return sum(x[t - n + 1 : t + 1]) / n if t >= n - 1 else NAN


def loop_rank(x: list[float], t: int) -> float:
    if math.isnan(x[t]):
        return NAN
    window: list[float] = []  # walk back from today and skip the empty days
    for value in reversed(x[: t + 1]):
        if not math.isnan(value) and len(window) < 252:
            window.append(value)
    if len(window) < 252:
        return NAN
    points = 0.0
    for value in window:
        if math.isclose(value, x[t], rel_tol=0, abs_tol=1e-12):
            points += 0.5
        elif value < x[t]:
            points += 1
    return 100 * points / 252


def loop_breadth(universe: pd.DataFrame) -> tuple[list[float], list[int]]:
    above, counted = [0] * len(universe), [0] * len(universe)
    for name in universe:
        seen: list[float] = []  # the prices that exist, without the empty days
        average = NAN
        for t, price in enumerate(universe[name].tolist()):
            if math.isnan(price):
                continue
            seen.append(price)
            if len(seen) < 50:
                continue
            average = sum(seen) / 50 if len(seen) == 50 else 2 / 51 * price + 49 / 51 * average
            counted[t] += 1
            above[t] += price > average
    share = [100 * a / c if c else NAN for a, c in zip(above, counted, strict=True)]
    return share, counted


def loop_components(equity: list[float], bond: list[float], universe: pd.DataFrame) -> pd.DataFrame:
    rows = len(equity)

    x = [NAN] + [math.log(equity[t] / equity[t - 1]) for t in range(1, rows)]
    v = [NAN] * rows
    variance = NAN
    for t in range(20, rows):
        if t == 20:
            mean = sum(x[1:21]) / 20
            variance = sum((value - mean) ** 2 for value in x[1:21]) / 19
        else:
            variance = 0.94 * variance + 0.06 * x[t] ** 2
        v[t] = 100 * math.sqrt(252) * math.sqrt(variance)
    volatility = [v[t] / loop_mean(v, t, 50) for t in range(rows)]

    momentum = [equity[t] / loop_mean(equity, t, 125) - 1 for t in range(rows)]

    breadth, _ = loop_breadth(universe)

    safe_haven = [NAN] * 20 + [
        (equity[t] / equity[t - 20] - 1) - (bond[t] / bond[t - 20] - 1) for t in range(20, rows)
    ]
    return pd.DataFrame(
        {
            "volatility": [100 - loop_rank(volatility, t) for t in range(rows)],
            "momentum": [loop_rank(momentum, t) for t in range(rows)],
            "breadth": [loop_rank(breadth, t) for t in range(rows)],
            "safe_haven": [loop_rank(safe_haven, t) for t in range(rows)],
        },
        index=universe.index,
    )


@pytest.mark.parametrize("seed", [1, 2])
def test_matches_the_loops(seed: int) -> None:
    equity, bond, universe = market(420, seed)
    universe.iloc[:200, 0] = NAN  # two stocks that start later
    universe.iloc[:330, 1] = NAN
    expected = loop_components(equity.tolist(), bond.tolist(), universe)
    result = sentiment_score(equity, bond, universe)
    pd.testing.assert_frame_equal(result[list(COMPONENTS)], expected, check_freq=False)
    for t in range(420):
        present = [value for value in expected.iloc[t] if not math.isnan(value)]
        score = sum(present) / len(present) if len(present) >= 3 else NAN
        assert result["score"].iloc[t] == pytest.approx(score, nan_ok=True)
        assert result["components_used"].iloc[t] == len(present)


# ---------- Worked out by hand ----------


def test_percentile_rank_by_hand() -> None:
    # Window 4, itself included. Row 3: 3 has 1 and 2 below, and 3 twice: (2 + 0.5*2)/4 = 75%.
    # Row 4: 1 in [2, 3, 3, 1]: (0 + 0.5)/4 = 12.5%. Row 5: 9 in [3, 3, 1, 9]: 3.5/4 = 87.5%.
    ranks = percentile_rank(pd.Series([1.0, 2.0, 3.0, 3.0, 1.0, 9.0]), window=4)
    np.testing.assert_allclose(ranks, [NAN, NAN, NAN, 75, 12.5, 87.5])


def test_percentile_rank_skips_empty_rows_by_hand() -> None:
    # Window 3. Row 4: the last three values are 1, 5, 3, so (1 + 0.5)/3 = 50%.
    # Row 6: 5, 3, 4, so (1 + 0.5)/3 = 50%. Row 7: 3, 4, 9, so 2.5/3. Empty rows stay empty.
    ranks = percentile_rank(pd.Series([1.0, NAN, 5.0, NAN, 3.0, NAN, 4.0, 9.0]), window=3)
    np.testing.assert_allclose(ranks, [NAN, NAN, NAN, NAN, 50, NAN, 50, 250 / 3])


@pytest.mark.parametrize("empty", [[], [100], [0, 7, 100, 101, 102]])
def test_percentile_rank_needs_252_values(empty: list[int]) -> None:
    # Rising values: the 252nd one that exists is the highest, 100 * 251.5/252. 251 are too few.
    values = pd.Series(np.arange(252.0 + len(empty)))
    values.iloc[empty] = NAN
    assert values.iloc[:-1].count() == 251
    ranks = percentile_rank(values)
    assert ranks.iloc[:-1].isna().all()
    assert ranks.iloc[-1] == pytest.approx(100 * 251.5 / 252)


def test_constant_prices() -> None:
    # Momentum, breadth and the return difference are 0 on every day: (0 + 0.5*252)/252 = 50.
    # Volatility is 0 / 0, which has no value, so 3 components remain.
    result = sentiment_score(*flat(400))
    last = result.iloc[-1]
    assert math.isnan(last["volatility"])
    assert last[["score", "momentum", "breadth", "safe_haven"]].tolist() == [50, 50, 50, 50]
    assert last["components_used"] == 3
    assert last["band"] == "neutral"


def test_volatility_is_reversed_and_the_others_are_not() -> None:
    # Quiet for 399 days (+0.1%, -0.1%), then the equity proxy and every stock fall 20%.
    # Volatility has its highest value: rank 100*251.5/252, reversed 100*0.5/252.
    # Momentum and the return difference have their lowest value: 100*0.5/252.
    equity, bond, universe = flat(400)
    wave = np.where(np.arange(400) % 2 == 0, 1.0, 1.001)
    wave[-1] = 0.8
    result = sentiment_score(equity * wave, bond, universe.mul(wave, axis=0))
    last = result.iloc[-1]
    for name in ("volatility", "momentum", "safe_haven"):
        assert last[name] == pytest.approx(100 * 0.5 / 252)
    assert last["breadth"] < 50
    assert last["band"] == "extreme_fear"


def test_breadth_counts_only_stocks_with_an_ema50() -> None:
    # Two stocks are flat (breadth 0) until one rises on row 300: breadth is 1/2 on rows 300 and
    # 301. The third stock starts on row 301 and has no EMA50, so it must not make that 1/3.
    # Rank on row 301: 250 zeros below and two equal, (250 + 0.5*2)/252. With 1/3 it is 250.5/252.
    equity, bond, universe = flat(302)
    universe.iloc[300:, 0] *= 1.1
    universe.iloc[:301, 2] = NAN
    breadth = sentiment_score(equity, bond, universe)["breadth"]
    assert breadth.iloc[299:].tolist() == pytest.approx(
        [NAN, 100 * 251.5 / 252, 100 * 251 / 252], nan_ok=True
    )


# ---------- Bands ----------


@pytest.mark.parametrize(
    ("score", "band"),
    [
        (0, "extreme_fear"),
        (24, "extreme_fear"),
        (24.499999, "extreme_fear"),
        (24.5, "fear"),  # round() gives 24
        (25, "fear"),
        (44, "fear"),
        (math.nextafter(44.5, 0), "fear"),
        (44.5, "neutral"),  # round() gives 44
        (45, "neutral"),
        (55, "neutral"),
        (55.499999, "neutral"),
        (55.5, "greed"),
        (56, "greed"),
        (75, "greed"),
        (75.499999, "greed"),
        (75.5, "extreme_greed"),
        (76, "extreme_greed"),
        (100, "extreme_greed"),
    ],
)
def test_band_edges(score: float, band: str) -> None:
    assert sentiment_band(score) == band


@pytest.mark.parametrize("score", [-0.1, 100.1, NAN])
def test_band_needs_a_real_score(score: float) -> None:
    with pytest.raises(ValueError, match="score must be from 0 to 100"):
        sentiment_band(score)


# ---------- Missing parts ----------


def test_needs_three_components() -> None:
    result = sentiment_score(*market(400))
    for name, row in FIRST_ROW.items():
        assert result[name].iloc[:row].isna().all()
        assert result[name].iloc[row:].notna().all()
    used = result["components_used"]
    assert (used.iloc[0], used.iloc[271], used.iloc[300], used.iloc[320], used.iloc[375]) == (
        0,
        1,
        2,
        3,
        4,
    )
    two, three = result.iloc[319], result.iloc[320]
    assert two["components_used"] == 2
    assert math.isnan(two["score"])
    assert pd.isna(two["band"])
    assert two[["breadth", "safe_haven"]].notna().all()  # still shown
    assert three["components_used"] == 3
    assert three["score"] == pytest.approx(
        (three["volatility"] + three["breadth"] + three["safe_haven"]) / 3
    )
    assert three["band"] == sentiment_band(three["score"])


@pytest.mark.parametrize("rows", [0, 1, 20, 21, 251, 271])
def test_short_history_is_empty(rows: int) -> None:
    result = sentiment_score(*market(rows))
    assert len(result) == rows
    assert result.drop(columns=["components_used", "breadth_stocks"]).isna().all(axis=None)


def test_universe_without_prices_leaves_three_components() -> None:
    equity, bond, universe = market(400)
    last = sentiment_score(equity, bond, universe * NAN).iloc[-1]
    assert math.isnan(last["breadth"])
    assert last["components_used"] == 3
    assert last["score"] == pytest.approx(
        (last["volatility"] + last["momentum"] + last["safe_haven"]) / 3
    )


@pytest.mark.parametrize("row", [0, 100, 299])
def test_missing_proxy_price_is_an_error(row: int) -> None:
    equity, bond, universe = market(300)
    broken = equity.copy()
    broken.iloc[row] = NAN
    with pytest.raises(ValueError, match=rf"equity_close is missing at .*\(row {row},"):
        sentiment_score(broken, bond, universe)
    broken = bond.copy()
    broken.iloc[row] = NAN
    with pytest.raises(ValueError, match=rf"bond_close is missing at .*\(row {row},"):
        sentiment_score(equity, broken, universe)


def with_gaps(universe: pd.DataFrame) -> pd.DataFrame:
    """The same prices with every kind of gap."""
    broken = universe.copy()
    broken.iloc[:60, 0] = NAN  # starts later
    broken.iloc[380, 1] = NAN  # one day
    broken.iloc[30:45, 2] = NAN  # during the warm-up of its EMA50
    broken.iloc[350:, 3] = NAN  # leaves the market
    broken.iloc[200:203] = NAN  # no stock at all
    broken.iloc[390] = NAN
    return broken


def test_gaps_match_the_loops() -> None:
    equity, bond, universe = market(420)
    universe = with_gaps(universe)
    expected = loop_components(equity.tolist(), bond.tolist(), universe)
    result = sentiment_score(equity, bond, universe)
    pd.testing.assert_frame_equal(result[list(COMPONENTS)], expected, check_freq=False)
    assert result["breadth_stocks"].tolist() == loop_breadth(universe)[1]


def test_stock_missing_for_one_day() -> None:
    # Six stocks count from row 49. Only the empty day has five.
    equity, bond, universe = market(420)
    universe.iloc[380, 1] = NAN
    counted = sentiment_score(equity, bond, universe)["breadth_stocks"]
    assert counted.tolist() == [0] * 49 + [6] * 331 + [5] + [6] * 39


def test_stock_missing_at_the_end() -> None:
    equity, bond, universe = market(420)
    universe.iloc[400:, 1] = NAN
    result = sentiment_score(equity, bond, universe)
    assert result["breadth_stocks"].tolist() == [0] * 49 + [6] * 351 + [5] * 20
    assert result["score"].iloc[320:].notna().all()


def test_empty_days_do_not_count_towards_the_ema50() -> None:
    # 10 empty days during the warm-up: the 50th price, and so the first EMA50, is on row 59.
    equity, bond, universe = market(80, stocks=1)
    universe.iloc[20:30] = NAN
    counted = sentiment_score(equity, bond, universe)["breadth_stocks"]
    assert counted.tolist() == [0] * 59 + [1] * 21


def test_ema50_continues_over_an_empty_day() -> None:
    # One flat stock: breadth is 0 and its rank 50. Row 310 is empty. On row 311 the price is 10%
    # higher, above the EMA50 that goes on from the flat price, so breadth is 100 at once.
    # That is the highest of the last 252 values that exist: 100*251.5/252.
    equity, bond, universe = flat(312, stocks=1)
    universe.iloc[310] = NAN
    universe.iloc[311] *= 1.1
    result = sentiment_score(equity, bond, universe)
    assert result["breadth_stocks"].tolist() == [0] * 49 + [1] * 261 + [0, 1]
    assert (result["breadth"].iloc[300:310] == 50).all()
    assert math.isnan(result["breadth"].iloc[310])
    assert result["breadth"].iloc[311] == pytest.approx(100 * 251.5 / 252)


@pytest.mark.parametrize("days", [1, 5])
def test_days_without_any_stock_price(days: int) -> None:
    # Only those days have no breadth, and the other three parts still give them a score.
    # The next day has a breadth again.
    equity, bond, universe = market(420)
    full = sentiment_score(equity, bond, universe)
    universe.iloc[400 : 400 + days] = NAN
    result = sentiment_score(equity, bond, universe)
    empty, after = result.iloc[400 : 400 + days], result.iloc[400 + days :]
    assert (empty["breadth_stocks"] == 0).all()
    assert empty["breadth"].isna().all()
    assert (empty["components_used"] == 3).all()
    np.testing.assert_allclose(
        empty["score"], empty[["volatility", "momentum", "safe_haven"]].mean(axis=1)
    )
    assert (after["breadth_stocks"] == 6).all()
    assert after["breadth"].notna().all()
    assert (after["components_used"] == 4).all()
    pd.testing.assert_frame_equal(result.iloc[:400], full.iloc[:400], check_exact=True)
    expected = loop_components(equity.tolist(), bond.tolist(), universe)
    pd.testing.assert_frame_equal(result[list(COMPONENTS)], expected, check_freq=False)


@pytest.mark.parametrize(("rows", "has_rank"), [(303, False), (304, True)])
def test_breadth_needs_252_days_that_have_one(rows: int, has_rank: bool) -> None:
    # Breadth starts on row 49 and 3 later days are empty: row 302 has the 251st value
    # (302 - 49 + 1 - 3 = 251) and row 303 the 252nd.
    equity, bond, universe = market(rows)
    universe.iloc[[100, 200, 201]] = NAN
    breadth = sentiment_score(equity, bond, universe)["breadth"]
    assert breadth.iloc[:303].isna().all()
    assert pd.notna(breadth.iloc[-1]) == has_rank


def test_gap_does_not_change_the_other_stocks() -> None:
    # On the days when TEST1 is empty, the result is the same as without TEST1 at all, provided
    # it was empty for the whole rank window. The other parts never change.
    equity, bond, universe = market(700)
    full = sentiment_score(equity, bond, universe)
    without = sentiment_score(equity, bond, universe.drop(columns="TEST1"))
    universe.iloc[400:, 1] = NAN
    result = sentiment_score(equity, bond, universe)
    pd.testing.assert_frame_equal(result.iloc[:400], full.iloc[:400], check_exact=True)
    pd.testing.assert_frame_equal(result.iloc[651:], without.iloc[651:], check_exact=True)
    others = ["volatility", "momentum", "safe_haven"]
    pd.testing.assert_frame_equal(result[others], full[others], check_exact=True)


@pytest.mark.parametrize("price", [0, -1, math.inf])
def test_impossible_stock_price_is_an_error(price: float) -> None:
    equity, bond, universe = market(300)
    universe.iloc[50, 2] = NAN  # allowed
    universe.iloc[100, 2] = price
    message = r"universe_close\['TEST2'\] must be a finite number above 0 .*\(row 100,"
    with pytest.raises(ValueError, match=message):
        sentiment_score(equity, bond, universe)


def test_inputs_must_describe_the_same_days() -> None:
    equity, bond, universe = market(30)
    with pytest.raises(ValueError, match="bond_close must have the same index"):
        sentiment_score(equity, bond.iloc[1:], universe)
    with pytest.raises(ValueError, match="universe_close must have the same index"):
        sentiment_score(equity, bond, universe.iloc[1:])


def test_universe_must_be_a_table_of_different_stocks() -> None:
    equity, bond, universe = market(30)
    with pytest.raises(TypeError, match="universe_close must be a pandas DataFrame"):
        sentiment_score(equity, bond, equity)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="more than one column"):
        sentiment_score(equity, bond, universe[["TEST0", "TEST0"]])


# ---------- Always true ----------

seeds = st.integers(0, 10_000)
decimals = st.sampled_from([None, 0, 1, 2])


@given(seeds, decimals)
@settings(deadline=None, max_examples=25)
def test_scores_stay_between_0_and_100(seed: int, places: int | None) -> None:
    inputs = market(400, seed, decimals=places)
    before = [item.copy(deep=True) for item in inputs]
    result = sentiment_score(*inputs)
    numbers = result[["score", *COMPONENTS]].iloc[375:]
    assert ((numbers >= 0) & (numbers <= 100)).all(axis=None)
    for item, copy in zip(inputs, before, strict=True):
        assert item.equals(copy)


@given(seeds, st.integers(0, 419), st.floats(0.1, 10))
@settings(deadline=None, max_examples=25)
def test_later_prices_do_not_change_earlier_scores(seed: int, t: int, factor: float) -> None:
    equity, bond, universe = market(420, seed)
    universe = with_gaps(universe)
    until_t = sentiment_score(equity, bond, universe).iloc[: t + 1]

    cut = sentiment_score(equity.iloc[: t + 1], bond.iloc[: t + 1], universe.iloc[: t + 1])
    pd.testing.assert_frame_equal(cut, until_t, check_exact=True, check_freq=False)

    _, _, other = market(420, seed + 1)
    equity.iloc[t + 1 :] *= factor
    bond.iloc[t + 1 :] /= factor
    universe.iloc[t + 1 :] = other.iloc[t + 1 :]
    changed = sentiment_score(equity, bond, universe).iloc[: t + 1]
    pd.testing.assert_frame_equal(changed, until_t, check_exact=True, check_freq=False)


@given(seeds, decimals, st.tuples(*[st.floats(1e-3, 1e3)] * 3))
@settings(deadline=None, max_examples=25)
def test_score_does_not_depend_on_the_price_level(
    seed: int, places: int | None, factors: tuple[float, float, float]
) -> None:
    equity, bond, universe = market(400, seed, decimals=places)
    expected = sentiment_score(equity, bond, universe)
    result = sentiment_score(equity * factors[0], bond * factors[1], universe * factors[2])
    pd.testing.assert_frame_equal(result, expected, rtol=0, atol=1e-9)


# ---------- Names ----------


def test_no_name_of_another_index_in_code_or_output() -> None:
    text = " ".join(sentiment_score(*market(400)).to_csv().split())
    for module in (quanttouchstone.sentiment, quanttouchstone.indicators):
        for file in pathlib.Path(module.__file__).parent.glob("*.py"):
            text += file.read_text(encoding="utf-8")
    for name in ("vix", "cnn", "fear & greed", "fear and greed"):
        assert name not in text.lower()

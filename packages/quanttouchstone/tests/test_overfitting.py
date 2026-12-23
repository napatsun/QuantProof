"""PBO by CSCV (spec 07, section 8; 12, sections 2 to 4).

No test expects a PBO of 0.5 from one random data set: it ranges from 0.22 to 0.72 there.
"""

import itertools
import math
from dataclasses import astuple, replace
from typing import Any

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from quanttouchstone.audit.overfitting import cscv, group_overfitting
from quanttouchstone.backtest import BTC_COSTS, US_COSTS
from quanttouchstone.backtest.configs import Config, comparison_group
from quanttouchstone.backtest.validation import Market, evaluate
from quanttouchstone.montecarlo.markets import simulate_market

LEVELS = [0.025, 0.05, 0.25, 0.5, 0.75, 0.95, 0.975]


def noise(days: int = 130, configs: int = 12, seed: int = 1) -> pd.DataFrame:
    return pd.DataFrame(np.random.default_rng(seed).normal(0.0003, 0.01, (days, configs)))


def loop_sharpe(values: list[float]) -> float | None:
    mean = math.fsum(values) / len(values)
    deviation = math.sqrt(math.fsum((x - mean) ** 2 for x in values) / (len(values) - 1))
    return None if deviation <= 1e-14 else mean / deviation


def loop_logits(table: pd.DataFrame, blocks: int) -> list[float | None]:
    """Lambda of each split, straight from the rules. None for a split without a choice."""
    columns = [table[name].tolist() for name in table]
    columns = [column[len(column) % blocks :] for column in columns]
    columns = [column for column in columns if loop_sharpe(column) is not None]
    size = len(columns[0]) // blocks
    logits: list[float | None] = []
    for chosen in itertools.combinations(range(blocks), blocks // 2):
        inside, outside = [], []
        for column in columns:
            days = [(t // size in chosen, value) for t, value in enumerate(column)]
            inside.append(loop_sharpe([value for used, value in days if used]))
            outside.append(loop_sharpe([value for used, value in days if not used]) or 0.0)
        present = [ratio for ratio in inside if ratio is not None]
        if not present:
            logits.append(None)
            continue
        own = outside[inside.index(max(present))]
        below, equal = sum(x < own for x in outside), sum(x == own for x in outside)
        omega = (below + (equal + 1) / 2) / (len(columns) + 1)
        logits.append(math.log(omega / (1 - omega)))
    return logits


def assert_same_as_loop(table: pd.DataFrame, blocks: int) -> None:
    result = cscv(table, blocks=blocks)
    every = loop_logits(table, blocks)
    logits = [value for value in every if value is not None]
    assert (result.splits, result.skipped_splits) == (len(logits), len(every) - len(logits))
    assert result.pbo == sum(value <= 0 for value in logits) / len(logits)
    assert result.logit is not None
    assert astuple(result.logit) == pytest.approx(np.quantile(logits, LEVELS))


# ---------- Reference value and loops ----------


def reference() -> pd.DataFrame:
    t, j = np.arange(1, 126)[:, np.newaxis], np.arange(10)
    return pd.DataFrame(0.0002 * j + 0.01 * np.sin((j + 1) * t + j**2))


def test_reference_value() -> None:
    result = cscv(reference(), blocks=10)
    assert result.pbo == pytest.approx(83 / 252, rel=1e-6)
    assert result.logit is not None
    assert result.logit.p50 == pytest.approx(1.504077397, rel=1e-6)
    assert (result.status, result.reason) == ("info", None)
    assert (result.configs, result.splits, result.blocks) == (10, 252, 10)
    assert (result.days, result.dropped_days, result.skipped_splits) == (120, 5, 0)


def test_same_as_a_loop() -> None:
    assert_same_as_loop(noise(), 10)
    assert_same_as_loop(reference(), 10)


def test_same_as_a_loop_with_16_blocks() -> None:
    """All 12,870 splits. This loop uses NumPy within a split to stay fast."""
    table = noise(130, 11, seed=3)
    result = cscv(table, blocks=16)
    assert (result.splits, result.days, result.dropped_days) == (12_870, 128, 2)

    values = table.to_numpy()[2:]
    below = 0
    for chosen in itertools.combinations(range(16), 8):
        used = np.isin(np.arange(128) // 8, chosen)
        inside, outside = values[used], values[~used]
        best = (inside.mean(axis=0) / inside.std(axis=0, ddof=1)).argmax()
        ratios = outside.mean(axis=0) / outside.std(axis=0, ddof=1)
        below += (ratios <= ratios[best]).sum() / 12 <= 0.5
    assert result.pbo == below / 12_870


def test_same_as_a_loop_with_cash_periods() -> None:
    """Flat in some halves: not chosen there, and a Sharpe ratio of 0 in the other half."""
    table = noise()
    for number in range(8):
        table.iloc[: 13 * (number + 1), number] = 0
    table[8] = 0.0
    table.iloc[-13:, 8] = noise()[8].iloc[-13:]
    assert_same_as_loop(table, 10)


def test_splits_without_a_choice_are_skipped() -> None:
    """All configs trade in blocks 0 and 1 only, so a half without both has no choice."""
    table = noise()
    table.iloc[26:] = 0
    result = cscv(table)
    without = math.comb(8, 5)
    assert (result.skipped_splits, result.splits) == (without, 252 - without)
    assert_same_as_loop(table, 10)


def test_no_split_has_a_choice() -> None:
    """The deviation of all days is just above the limit of 1e-14, and that of each half below."""
    values = np.repeat(np.tile([0.0, 2.01e-14], 5), 12)
    result = cscv(pd.DataFrame({number: values for number in range(10)}))
    assert (result.status, result.reason, result.pbo) == ("skipped", "NO_SPLITS", None)
    assert (result.splits, result.skipped_splits, result.configs) == (0, 252, 10)


# ---------- Equal Sharpe ratios ----------


def test_equal_configs() -> None:
    """The first is chosen, and all share the middle rank: lambda is 0, which counts as <= 0."""
    column = noise()[0]
    result = cscv(pd.DataFrame({number: column for number in range(10)}))
    assert result.pbo == 1
    assert result.logit is not None
    assert set(astuple(result.logit)) == {0.0}


def test_the_first_of_equal_configs_is_chosen() -> None:
    """Configs 0 and 1 are equal on the first half of the days and best there.

    On the other days one is the best and the other the worst, so their order decides.
    """
    table = noise(120, 12, seed=2) - 0.002
    table[0] = table[1] = noise(120, 1, seed=9)[0] + 0.05
    good, bad = table[0].copy(), table[0].copy()
    bad.iloc[60:] -= 0.2
    for first, second in ((good, bad), (bad, good)):
        table[0], table[1] = first, second
        assert_same_as_loop(table, 10)
    table[0], table[1] = good, bad
    good_first = cscv(table)
    table[0], table[1] = bad, good
    bad_first = cscv(table)
    assert good_first.pbo is not None and bad_first.pbo is not None
    assert good_first.pbo < bad_first.pbo


# ---------- Rules that always hold ----------


@settings(max_examples=25, deadline=None)
@given(seed=st.integers(0, 10**6), days=st.integers(120, 200), configs=st.integers(10, 30))
def test_pbo_is_a_share_and_the_order_does_not_matter(seed: int, days: int, configs: int) -> None:
    table = noise(days, configs, seed)
    result = cscv(table)
    assert result.pbo is not None and 0 <= result.pbo <= 1
    order = np.random.default_rng(seed).permutation(configs)
    assert cscv(table[order]) == result


def test_a_config_that_is_always_best_has_a_pbo_of_0() -> None:
    table = noise()
    table[5] += 0.05
    result = cscv(table)
    assert result.pbo == 0
    assert result.logit is not None
    assert result.logit.p50 == pytest.approx(math.log(12))


# ---------- Edges ----------


def test_9_and_10_configs() -> None:
    few = cscv(noise(configs=9))
    assert (few.status, few.reason) == ("not_applicable", "TOO_FEW_CONFIGS")
    assert (few.pbo, few.logit, few.splits, few.configs) == (None, None, 0, 9)
    assert cscv(noise(configs=10)).status == "info"


def test_flat_configs_do_not_count() -> None:
    table = noise(configs=11)
    table[3] = 0.0
    table[7] = 0.001  # flat, but not at 0
    result = cscv(table)
    assert (result.status, result.configs, result.flat_configs) == ("not_applicable", 9, 2)
    table[11] = noise(seed=8)[0]
    result = cscv(table)
    assert (result.status, result.configs, result.flat_configs) == ("info", 10, 2)
    assert result == replace(cscv(table.drop(columns=[3, 7])), flat_configs=2)


def test_a_config_that_varies_only_on_dropped_days_is_flat() -> None:
    table = noise(125, 11)
    table.iloc[5:, 0] = 0
    assert cscv(table).flat_configs == 1


@pytest.mark.parametrize(
    ("days", "blocks", "used", "status"),
    [
        (120, 10, 120, "info"),
        (119, 10, 110, "skipped"),
        (128, 16, 128, "info"),
        (127, 16, 112, "skipped"),
        (7, 10, 0, "skipped"),
        (0, 10, 0, "skipped"),
    ],
)
def test_half_of_the_blocks_needs_60_days(days: int, blocks: int, used: int, status: str) -> None:
    result = cscv(noise(days), blocks=blocks)
    assert (result.status, result.days, result.dropped_days) == (status, used, days - used)
    assert result.reason == (None if status == "info" else "TOO_FEW_DAYS")


def test_the_oldest_days_are_dropped() -> None:
    table = noise(129)
    result = cscv(table)
    assert result.dropped_days == 9
    assert replace(result, dropped_days=0) == cscv(table.iloc[9:])


def test_wrong_input() -> None:
    with pytest.raises(ValueError, match="blocks must be one of"):
        cscv(noise(), blocks=12)
    with pytest.raises(TypeError, match="DataFrame"):
        cscv(noise()[0])
    table = noise()
    table.iloc[4, 2] = np.nan
    with pytest.raises(ValueError, match=r"excess_returns\[2\] is missing at 4"):
        cscv(table)


def test_input_stays_the_same() -> None:
    table = noise()
    before = table.copy()
    cscv(table)
    pd.testing.assert_frame_equal(table, before)


# ---------- With a comparison group ----------


def test_uses_the_comparison_group() -> None:
    prices = simulate_market(
        "gbm", days=700, seed=5, volatility=0.16, mean_return=0.05, periods_per_year=252
    )
    data = Market(1, "SIM", "USD", 252, prices)
    base = Config(
        "sma_cross",
        {"fast": 5, "slow": 40},
        (1,),
        prices.index[-300],
        prices.index[-1],
        US_COSTS,
        0.02,
    )
    group = [
        replace(base, params={"fast": fast, "slow": slow})
        for fast in (5, 10)
        for slow in range(40, 90, 10)
    ]
    others: list[Any] = [
        replace(base, start=prices.index[-200]),  # another window
        replace(base, costs=BTC_COSTS),  # the same config after the costs of the run
    ]
    family = [*group, *others]
    assert comparison_group(base, family) == tuple(group)

    result = group_overfitting(base, family, data)
    returns = {
        number: evaluate(member, data).backtest.excess_returns
        for number, member in enumerate(group)
    }
    assert result == cscv(pd.DataFrame(returns))
    assert (result.configs, result.days, result.dropped_days) == (10, 290, 9)
    with pytest.raises(ValueError, match="must contain the config"):
        group_overfitting(base, family[1:-1], data)

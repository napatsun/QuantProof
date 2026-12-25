"""Dividends of the events against those in the adjusted prices (spec 03, section 3.5).

All prices are made up and rounded to cents. `made_up` also made the table in spec 06, section 3.
"""

import random
from collections.abc import Sequence
from datetime import date, timedelta

import pytest

from pipelines.jobs._ratios import (
    AS_PAID,
    NOT_POSSIBLE,
    Change,
    Payment,
    Price,
    check_dividends,
    dividend_yield,
)

END = date(2026, 12, 24)
SESSIONS = [day for n in range(500, -1, -1) if (day := END - timedelta(days=n)).weekday() < 5]
QUARTER = 63
MISMATCH = "DIVIDEND_MISMATCH"


def seeded(number: int) -> random.Random:
    return random.Random(number)  # noqa: S311 - the same made-up prices in every run


type Made = tuple[Price, dict[date, tuple[float, float]], list[Payment]]


def made_up(
    dice: random.Random,
    level: float,
    paid: float,
    move: float = 0.03,
    jumps: Sequence[tuple[int, float]] = (),
) -> Made:
    """A stock that ends at `level` and pays the part `paid` of it in a year, four times.

    `jumps` are other changes of the price that `adj_close` removes: place and part that is left.
    """
    walk = [1.0]
    for _ in SESSIONS[1:]:
        walk.append(walk[-1] * (1 + dice.gauss(0, move)))
    left = dict(jumps)
    closes, part = [0.0] * len(walk), 1.0
    for place in range(len(walk) - 1, -1, -1):
        closes[place] = round(level * walk[place] / walk[-1] / part, 2)
        part *= left.get(place, 1)
    amount = level * paid / 4
    places = range(dice.randrange(1, QUARTER), len(walk), QUARTER)
    factor, prices = 1.0, {}
    for place in range(len(walk) - 1, -1, -1):
        prices[SESSIONS[place]] = closes[place], round(closes[place] * factor, 2)
        if place in places:
            factor *= 1 - amount / closes[place - 1]
        factor *= left.get(place, 1)
    payments = [Payment(SESSIONS[place], amount) for place in places] if paid else []
    return Price(END, closes[-1]), prices, payments


def lose_two(payments: list[Payment]) -> list[Payment]:
    """Without the first two of the last 365 days, like after a new symbol."""
    lost = [one for one in payments if one.ex_date > END - timedelta(days=365)][:2]
    return [one for one in payments if one not in lost]


def check(made: Made, payments: list[Payment], *changes: Change) -> str | None:
    return check_dividends(made[0], made[1], payments, changes, AS_PAID)


@pytest.mark.parametrize("level", [2, 3, 5, 8, 50])
@pytest.mark.parametrize("paid", [0.01, 0.04])
def test_all_dividends_are_there(level: float, paid: float) -> None:
    """Cheap stocks too: rounding alone is never a mismatch."""
    dice = seeded(1)
    for _ in range(40):
        made = made_up(dice, level, paid)
        assert check(made, made[2]) != MISMATCH


@pytest.mark.parametrize(("level", "paid"), [(20, 0.01), (50, 0.01), (50, 0.04), (400, 0.02)])
def test_dividends_are_missing(level: float, paid: float) -> None:
    dice = seeded(2)
    for _ in range(40):
        made = made_up(dice, level, paid)
        assert check(made, lose_two(made[2])) == MISMATCH
        assert check(made, []) == MISMATCH  # none at all
        assert check(made, made[2]) is None


def test_the_yield_is_higher_than_in_the_prices() -> None:
    made = made_up(seeded(3), 50, 0.02)
    twice = [Payment(one.ex_date, 2 * one.amount) for one in made[2]]
    assert check(made, twice) == MISMATCH


def test_a_check_that_is_not_possible_is_not_silent() -> None:
    """Never no answer: the loss of half is found, or it is said that it cannot be."""
    dice = seeded(4)
    for level, paid in ((2, 0.005), (2, 0.01), (1, 0.02)):
        for _ in range(40):
            made = made_up(dice, level, paid)
            assert check(made, made[2]) == NOT_POSSIBLE
    for level, paid in ((2, 0.02), (3, 0.01), (8, 0.005)):  # sometimes found
        for _ in range(40):
            made = made_up(dice, level, paid)
            assert check(made, lose_two(made[2])) is not None
    for _ in range(40):
        made = made_up(dice, 50, 0.005)
        assert check(made, made[2]) is None
        assert check(made_up(dice, 2, 0), []) is None  # it pays nothing


def flat(*amounts: tuple[int, float], price: float = 100.0) -> Made:
    """The same price every day, not rounded, and dividends at these places."""
    paid = dict(amounts)
    factor, prices = 1.0, {}
    for place in range(len(SESSIONS) - 1, -1, -1):
        prices[SESSIONS[place]] = price, price * factor
        factor *= 1 - paid.get(place, 0) / price
    return Price(END, price), prices, [Payment(SESSIONS[place], paid[place]) for place in paid]


@pytest.mark.parametrize(
    ("true", "listed", "expected"),
    [
        (0.19, 0.0, None),  # less than 0.002 of the price
        (0.21, 0.0, MISMATCH),
        (0.0, 0.21, MISMATCH),
        (4.0, 3.45, None),  # less than 15% of the larger one
        (4.0, 3.35, MISMATCH),
        (3.45, 4.0, None),
        (3.35, 4.0, MISMATCH),
    ],
)
def test_the_limits(true: float, listed: float, expected: str | None) -> None:
    made = flat((300, true))
    assert check(made, [Payment(SESSIONS[300], listed)]) == expected


def test_only_the_last_365_days_count() -> None:
    old = next(n for n, day in enumerate(SESSIONS) if day > END - timedelta(days=365))
    assert check(flat((old - 1, 5)), []) is None
    assert check(flat((old, 5)), []) == MISMATCH


def test_a_split_in_between() -> None:
    """`close` is after the split, and the source writes the dividend from before it as paid."""
    made = flat((250, 1.0), (320, 1.0))
    payments = [Payment(SESSIONS[250], 4.0), Payment(SESSIONS[320], 1.0)]
    change = Change("split", SESSIONS[300], 4)
    assert check(made, payments, change) is None
    assert check(made, payments[1:], change) == MISMATCH
    assert check(made, payments) == MISMATCH  # the split is not known


@pytest.mark.parametrize("kind", ["spin_off", "stock_dividend"])
def test_only_the_day_of_another_change_is_left_out(kind: str) -> None:
    made = made_up(seeded(5), 50, 0.04, jumps=[(280, 0.7)])
    change = Change(kind, SESSIONS[280], 0.25)
    before = [one for one in made[2] if one.ex_date < change.ex_date]
    if kind == "stock_dividend":  # the yield is empty, so there is nothing to check
        assert dividend_yield(made[0], made[2], [change], AS_PAID).value is None
        assert check(made, made[2], change) is None
        return
    assert check(made, made[2]) == MISMATCH
    assert check(made, made[2], change) is None
    assert before
    assert check(made, [one for one in made[2] if one not in before], change) == MISMATCH


def test_a_stock_dividend_before_all_cash_dividends() -> None:
    made = flat((250, 30.0), (320, 2.0))
    change = Change("stock_dividend", SESSIONS[250], 1.3)
    assert check(made, made[2][1:], change) is None
    assert check(made, [], change) == MISMATCH


def test_a_dividend_on_the_day_of_a_spin_off() -> None:
    """It cannot be told from the spin-off, so it is left out on both sides."""
    made = flat((250, 2.0), (300, 30.0))
    payments = [made[2][0], Payment(SESSIONS[300], 2.0)]
    assert check(made, payments, Change("spin_off", SESSIONS[300], 0.25)) is None

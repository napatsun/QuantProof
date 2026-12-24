"""Trade Check (spec 07, section 10; reference values in spec 12, section 2)."""

import json
import logging
import math
import re
import time
from collections.abc import Callable
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from quanttouchstone.audit import _random as audit_random
from quanttouchstone.audit.deflated_sharpe import deflated_sharpe
from quanttouchstone.backtest import _random as backtest_random
from quanttouchstone.montecarlo import _random as montecarlo_random
from quanttouchstone.synthetic import _random as synthetic_random
from quanttouchstone.tradecheck import (
    CsvInvalid,
    Message,
    Problem,
    TradeCheck,
    _random,
    check,
    check_equity,
    check_trades,
)
from quanttouchstone.tradecheck.messages import ANSWERS, LIMITATIONS, NOTES, REASONS
from quanttouchstone.tradecheck.reader import (
    CODES,
    MAX_BYTES,
    MAX_ROWS,
    TRADE_COLUMNS,
    read_equity,
    read_trades,
)

WEB = Path(__file__).parents[3] / "apps/web"
HEADER = ",".join(TRADE_COLUMNS)
REFERENCE = (
    "A,long,2026-01-01,2026-01-02,100,10,11,1",
    "B,short,2026-01-01,2026-01-03,50,20,18,1",
    "C,buy,2026-01-01,2026-01-04,200,5,4.5,2",
    "D,LONG,2026-01-01,2026-01-05,10,100,103,0",
)
GOOD = REFERENCE[0]


def trades_csv(*rows: str, header: str = HEADER) -> bytes:
    return "\n".join((header, *rows, "")).encode()


def equity_csv(*rows: str, header: str = "date,equity,net_flow") -> bytes:
    return "\n".join((header, *rows, "")).encode()


def trades_with(profits: Any) -> bytes:
    """One trade per day with these profits."""
    first = date(2015, 1, 1)
    days = (first + timedelta(days=number) for number in range(len(profits)))
    return trades_csv(
        *(
            f"A,long,{day},{day},1,1000,{1000 + float(profit)!r},0"
            for day, profit in zip(days, profits, strict=True)
        )
    )


def trades_on_days(profits: Any) -> bytes:
    """One line of `profits` for each day, with one trade per column."""
    first = date(2015, 1, 1)
    return trades_csv(
        *(
            f"S{column},long,{first + timedelta(days=row)},{first + timedelta(days=row)},"
            f"1,1000,{1000 + float(profit)!r},0"
            for row, line in enumerate(profits)
            for column, profit in enumerate(line)
        )
    )


def equity_with(returns: Any) -> bytes:
    values = 10_000 * np.cumprod(np.concatenate(([1.0], 1 + np.asarray(returns))))
    first = date(2015, 1, 1)
    return equity_csv(
        *(f"{first + timedelta(days=row)},{float(value)!r}" for row, value in enumerate(values)),
        header="date,equity",
    )


def run(data: bytes, **options: Any) -> TradeCheck:
    return check_trades(data, **{"initial_capital": 10_000, "n_tried": 1, **options})


def keys(result: TradeCheck) -> list[str]:
    return [reason.key.removeprefix("tradecheck.reasons.") for reason in result.reasons]


def problems(data: bytes, read: Callable[..., Any] = read_trades) -> list[Problem]:
    with pytest.raises(CsvInvalid) as error:
        read(data, None)
    return list(error.value.problems)


def noise(count: int, *, mean: float = 0, seed: int = 0) -> Any:
    return np.random.default_rng([seed, count]).normal(mean, 1, count) * 10


# Reference values


def test_reference_trades() -> None:
    result = run(trades_csv(*REFERENCE))
    assert result.verdict == "INCONCLUSIVE"
    assert (result.n_trades, result.n_days) == (4, 4)
    assert (result.winning_days, result.losing_days) == (3, 1)
    assert result.concentration.total == pytest.approx(126, rel=1e-6)
    assert result.luck.mean == pytest.approx(126 / 4 / 10_000, rel=1e-6)
    assert result.drawdown.actual == pytest.approx(-0.010001961169, rel=1e-6)
    assert [cost.bps for cost in result.costs.added] == [5, 10, 20]
    assert [cost.profit for cost in result.costs.added] == pytest.approx(
        [122.035, 118.07, 110.14], rel=1e-6
    )
    assert result.costs.break_even_bps == pytest.approx(158.8902900, rel=1e-6)
    assert (result.concentration.removed, result.concentration.remaining) == (1, 27)
    # No numbers from a bootstrap or a DSR that rest on too little data.
    assert (result.luck.low, result.luck.high, result.luck.dsr) == (None, None, None)
    assert (result.drawdown.simulated_95, result.drawdown.probability) == (None, None)


def test_reference_profit_of_each_trade() -> None:
    profits, traded = check._profits(read_trades(trades_csv(*REFERENCE), None).rows, 0)
    assert profits == pytest.approx([99, 99, -102, 30], rel=1e-6)
    assert traded.sum() == pytest.approx(7930)


def test_extra_cost_comes_first() -> None:
    result = run(trades_csv(*REFERENCE), extra_cost_bps=10)
    assert result.concentration.total == pytest.approx(118.07, rel=1e-6)
    assert result.costs.break_even_bps == pytest.approx(148.8902900, rel=1e-6)
    assert result.costs.extra_cost_bps == 10
    assert result.costs.message.args["extra_cost_bps"] == 10
    assert result.costs.added[0].profit == pytest.approx(114.105, rel=1e-6)
    assert result.drawdown.actual < run(trades_csv(*REFERENCE)).drawdown.actual


def test_reference_equity() -> None:
    data = equity_csv("2026-01-01,100,0", "2026-01-02,110,5", "2026-01-03,105,0")
    returns = check._daily_returns(read_equity(data, None).rows)
    assert returns == pytest.approx([0.05, -0.0454545455], rel=1e-6)
    result = check_equity(data, n_tried=1)
    assert result.concentration.total == pytest.approx(1.05 * (105 / 110) - 1)
    assert result.concentration.remaining == pytest.approx(105 / 110 - 1)
    assert result.drawdown.actual == pytest.approx(105 / 110 - 1)
    assert result.costs.break_even_bps is None
    assert result.costs.message.key.endswith("not_enough_data")


# The four answers


def test_extra_cost_can_turn_wins_into_losses() -> None:
    data = trades_with([1.0] * 40)
    assert (run(data).winning_days, run(data).losing_days) == (40, 0)
    result = run(data, extra_cost_bps=10)  # costs 2 per trade
    assert (result.winning_days, result.losing_days) == (0, 40)
    assert result.costs.break_even_bps is None
    assert result.costs.message == Message(
        "tradecheck.answers.costs.no_profit", {"extra_cost_bps": 10}
    )
    assert result.concentration.message.key.endswith("no_profit")


def test_a_result_of_zero_is_neither_win_nor_loss() -> None:
    # 0.1 * 3 - 0.3 is not exactly 0 in floats.
    zero = "A,long,2026-01-01,2026-01-03,3,1,1.1,0.3"
    result = run(trades_csv(zero, GOOD))
    assert (result.n_trades, result.n_days) == (2, 2)
    assert (result.winning_days, result.losing_days) == (1, 0)
    days = check_equity(equity_csv("2026-01-01,100,0", "2026-01-02,130.1,30.1"), n_tried=1)
    assert (days.n_days, days.winning_days, days.losing_days) == (1, 0, 0)


@pytest.mark.parametrize(("count", "removed"), [(1, 1), (39, 1), (40, 2), (59, 2), (60, 3)])
def test_number_of_best_trades_removed(count: int, removed: int) -> None:
    assert run(trades_with(noise(count))).concentration.removed == removed


def test_concentrated_profit() -> None:
    profits = [-1.0] * 20 + [1.0] * 19 + [50.0]
    result = run(trades_with(profits))
    assert result.concentration.message.key.endswith("concentrated")
    assert result.concentration.remaining == pytest.approx(-2)
    assert run(trades_with([-1.0, 3.0] * 20)).concentration.message.key.endswith("spread")


def test_drawdown_of_trades_is_not_compounded_and_ends_at_minus_one() -> None:
    lost = run(trades_with([-60.0, -60.0, 500.0]), initial_capital=100)
    assert lost.drawdown.actual == -1
    exactly = run(trades_with([-50.0, -50.0]), initial_capital=100)
    assert exactly.drawdown.actual == -1
    half = run(trades_with([-25.0, -25.0]), initial_capital=100)
    assert half.drawdown.actual == pytest.approx(-0.5)
    simulated = run(trades_with([9.0, -8.0] * 100), initial_capital=10)
    assert simulated.drawdown.simulated_95 == -1


def test_drawdown_level() -> None:
    data = trades_with(noise(60))
    results = [run(data, drawdown_level=level).drawdown for level in (-0.001, -0.01, -0.5)]
    chances = [result.probability for result in results]
    assert chances[0] == 1
    assert chances[2] == 0
    assert chances[0] > (chances[1] or 0) > chances[2]
    assert len({result.simulated_95 for result in results}) == 1


# The verdict


def test_evidence_and_its_numbers() -> None:
    profits = noise(200, mean=0.5)
    result = run(trades_with(profits))
    assert result.verdict == "EVIDENCE_FOUND"
    assert keys(result) == ["evidence"]
    luck = result.luck
    assert luck.low is not None and luck.high is not None and luck.dsr is not None
    assert 0 < luck.low < luck.mean < luck.high
    # The same DSR as the audit, which has a minimum of 60 returns of its own.
    same = deflated_sharpe(pd.Series(profits / 10_000), [None], n_trials=1, periods_per_year=1)
    assert luck.dsr == pytest.approx(same.dsr)
    assert luck.sharpe == pytest.approx(same.sharpe)


def test_no_evidence_has_every_reason() -> None:
    result = run(trades_with(noise(60, seed=1) - 1))
    assert (result.verdict, keys(result)) == ("NO_EVIDENCE", ["interval", "dsr"])


def test_more_tries_never_help() -> None:
    order = ["NO_EVIDENCE", "EVIDENCE_FOUND"]
    for mean in (0.2, 0.3, 0.5):
        results = [
            run(trades_with(noise(100, mean=mean)), n_tried=tried)
            for tried in (1, 2, 5, 20, 1_000, 10**9)
        ]
        ranks = [order.index(result.verdict) for result in results]
        assert ranks == sorted(ranks, reverse=True)
        scores = [result.luck.dsr or 0 for result in results]
        assert scores == sorted(scores, reverse=True)
    assert ranks[0] == 1 and ranks[-1] == 0
    assert keys(results[-1]) == ["dsr"]


@pytest.mark.parametrize(("count", "enough"), [(29, False), (30, True)])
def test_minimum_of_closing_days(count: int, enough: bool) -> None:
    # Two trades each day: the number of trades is always enough.
    result = run(trades_on_days(noise(2 * count).reshape(count, 2)))
    assert (result.n_trades, result.n_days) == (2 * count, count)
    assert (result.verdict != "INCONCLUSIVE") == enough
    assert ("too_few" in keys(result)) == (not enough)


@pytest.mark.parametrize(("days", "enough"), [(119, False), (120, True)])
def test_minimum_of_days(days: int, enough: bool) -> None:
    result = check_equity(equity_with(noise(days) / 1_000), n_tried=1)
    assert (result.n_days, result.n_trades, result.format) == (days, None, "equity")
    assert (result.verdict != "INCONCLUSIVE") == enough
    if not enough:
        assert result.reasons[0].args == {"unit": "days", "count": 119, "required": 120}


@pytest.mark.parametrize("side", [1, -1])
@pytest.mark.parametrize(("few", "enough"), [(4, False), (5, True)])
def test_minimum_of_winning_and_losing_days(side: int, few: int, enough: bool) -> None:
    values = side * np.array([-2.0] * few + [1.0, 1.5] * 70)
    reason = "too_few_losses" if side == 1 else "too_few_wins"
    for result in (
        run(trades_with(values)),
        check_equity(equity_with(values / 1_000), n_tried=1),
    ):
        assert (result.verdict != "INCONCLUSIVE") == enough
        assert (keys(result) == [reason]) == (not enough)


def test_equal_results() -> None:
    result = run(trades_with([1.0] * 50))
    assert (result.verdict, keys(result)) == ("INCONCLUSIVE", ["too_few_losses"])
    # Both sides are there, but next to this capital nothing varies.
    result = run(trades_with([1.0, -1.0] * 30), initial_capital=1e20)
    assert (result.verdict, keys(result)) == ("INCONCLUSIVE", ["no_dsr"])
    assert result.luck.dsr is None


def test_limitations_are_always_there() -> None:
    for data in (trades_csv(GOOD), trades_with(noise(60)), trades_with(noise(200, mean=0.5))):
        found = run(data, n_tried=7).limitations
        assert [message.key for message in found] == list(LIMITATIONS)
        assert found[2].args == {"n_tried": 7}
    account = check_equity(equity_with(noise(130) / 1_000), n_tried=7)
    assert [message.key for message in account.limitations] == [
        key for key in LIMITATIONS if key != "tradecheck.limitations.overlapping_trades"
    ]
    assert account.notes == ()


# One result per day


def test_trades_that_close_on_the_same_day_are_one_result() -> None:
    lines = np.random.default_rng(5).normal(1, 10, (40, 3))
    many, one = run(trades_on_days(lines)), run(trades_with(lines.sum(axis=1)))
    assert (many.n_trades, many.n_days, one.n_trades) == (120, 40, 40)
    assert many.verdict == one.verdict
    for name in ("mean", "low", "high", "sharpe", "dsr"):
        assert getattr(many.luck, name) == pytest.approx(getattr(one.luck, name)), name
    assert many.drawdown.actual == pytest.approx(one.drawdown.actual)
    assert many.drawdown.simulated_95 == pytest.approx(one.drawdown.simulated_95)
    # These two still look at single trades.
    assert (many.concentration.removed, one.concentration.removed) == (6, 2)
    assert many.notes == (Message("tradecheck.notes.daily_results", {"trades": 120, "days": 40}),)


def test_many_trades_on_one_day_are_not_enough() -> None:
    result = run(trades_on_days(noise(200, mean=0.5).reshape(1, 200)))
    assert (result.verdict, result.n_trades, result.n_days) == ("INCONCLUSIVE", 200, 1)
    assert result.reasons[0] == Message(
        "tradecheck.reasons.too_few", {"unit": "closing_days", "count": 1, "required": 30}
    )
    assert result.luck.dsr is None


def test_wins_and_losses_that_cancel_within_a_day() -> None:
    result = run(trades_on_days([[0.1, 0.2, -0.3], [5, -6, 0], [5, -4, 0]]))
    assert (result.n_days, result.winning_days, result.losing_days) == (3, 1, 1)


def test_day_of_an_exit_with_an_offset_is_in_utc() -> None:
    # 2 January 03:00 in Thailand is still 1 January in UTC.
    late = "A,long,2026-01-01T00:00+07:00,2026-01-02T03:00+07:00,1,100,101,0"
    early = "A,long,2026-01-01T00:00+07:00,2026-01-01T12:00+07:00,1,100,101,0"
    assert run(trades_csv(late, early)).n_days == 1
    without = [row.replace("+07:00", "") for row in (late, early)]
    assert run(trades_csv(*without)).n_days == 2


# The same result for the same history


def test_order_of_the_rows_does_not_matter() -> None:
    random = np.random.default_rng(3)
    rows = [
        f"S{random.integers(3)},{'long' if random.random() < 0.5 else 'short'},2026-01-01,"
        f"2026-01-{random.integers(2, 9):02d},{random.integers(1, 4)},100,"
        f"{random.normal(100, 3):.1f},0"
        for _ in range(80)
    ]
    expected = run(trades_csv(*rows))
    for _ in range(3):
        random.shuffle(rows)
        assert run(trades_csv(*rows)) == expected
    header, *days = equity_with(noise(130) / 1_000).decode().split()
    expected = check_equity(equity_csv(*days, header=header), n_tried=1)
    random.shuffle(days)
    assert check_equity(equity_csv(*days, header=header), n_tried=1) == expected


def test_seed() -> None:
    data = trades_with(noise(60))
    assert run(data, seed=1) == run(data, seed=1)
    assert run(data, seed=1).luck.low != run(data, seed=2).luck.low
    assert run(data).rounds == 2_000


def test_random_stream_is_our_own() -> None:
    others = (audit_random, backtest_random, montecarlo_random, synthetic_random)
    assert len({module.MODULE_KEY for module in (_random, *others)}) == 5
    assert _random.stream_seed(42, "bootstrap") == 8866374238376347831


def test_order_and_symbols_within_a_day_do_not_matter() -> None:
    random = np.random.default_rng(9)
    _, *rows = trades_on_days(random.normal(1, 10, (40, 8))).decode().split()
    expected = run(trades_csv(*rows))
    assert expected.luck.dsr is not None
    for _ in range(3):
        random.shuffle(rows)
        renamed = [f"R{random.integers(1_000)},{row.partition(',')[2]}" for row in rows]
        assert run(trades_csv(*renamed)) == expected


# Simulated histories


def share_found(
    draw: Callable[[np.random.Generator], Any],
    count: int,
    write: Callable[[Any], bytes] = trades_with,
) -> float:
    found = 0
    for number in range(count):
        data = write(draw(np.random.default_rng([number, count])))
        found += run(data, initial_capital=100_000, seed=number).verdict == "EVIDENCE_FOUND"
    return found / count


@pytest.mark.parametrize("size", [30, 60, 200])
def test_luck_is_rarely_called_evidence(size: int) -> None:
    assert share_found(lambda random: random.normal(0, 10, size), 500) <= 0.06


@pytest.mark.parametrize(("days", "rho"), [(30, 0.6), (30, 0.9), (60, 0.9)])
def test_trades_of_a_day_that_move_together_are_not_evidence(days: int, rho: float) -> None:
    """No skill, ten trades a day, and a part of each result that all trades of the day share."""

    def draw(random: np.random.Generator) -> Any:
        shared, own = random.normal(0, 10, (days, 1)), random.normal(0, 10, (days, 10))
        return rho**0.5 * shared + (1 - rho) ** 0.5 * own

    assert share_found(draw, 1_000, trades_on_days) <= 0.06


def test_skill_in_many_trades_a_day_is_found() -> None:
    assert share_found(lambda random: random.normal(3, 10, (30, 5)), 200, trades_on_days) > 0.5


@pytest.mark.parametrize(("size", "edge"), [(30, 0.5), (60, 0.5), (200, 0.3)])
def test_a_clear_edge_is_found_most_of_the_time(size: int, edge: float) -> None:
    assert share_found(lambda random: random.normal(edge * 10, 10, size), 100) > 0.5


def test_rare_large_losses(monkeypatch: pytest.MonkeyPatch) -> None:
    """Wins 95% of the time, but the mean is 0. The sizes vary a little, as in real trades."""

    def draw(random: np.random.Generator) -> Any:
        return np.where(random.random(30) < 0.95, 1, -19) * random.uniform(0.8, 1.2, 30)

    assert share_found(draw, 200) <= 0.01
    monkeypatch.setattr(check, "MIN_LOSING_DAYS", 0)
    assert share_found(draw, 200) > 0.1  # what the rule prevents


# The file


@pytest.mark.parametrize(
    "data",
    [
        b"\xef\xbb\xbf" + trades_csv(*REFERENCE),
        trades_csv(*REFERENCE).replace(b"\n", b"\r\n"),
        trades_csv(*REFERENCE).replace(b"\n", b"\n\n"),
        trades_csv(*REFERENCE).replace(b",", b" , "),
        trades_csv(*REFERENCE).rstrip(),
    ],
    ids=["BOM", "CRLF", "empty lines", "spaces", "no last line end"],
)
def test_same_file_in_another_form(data: bytes) -> None:
    assert run(data) == run(trades_csv(*REFERENCE))


def test_columns() -> None:
    rows = [f"note,{row}" for row in REFERENCE]
    header = "Note," + HEADER.replace("fees", "Commission").replace("symbol", "Ticker")
    names = {"fees": "Commission", "symbol": " Ticker "}
    result = run(trades_csv(*rows, header=header), columns=names)
    assert result.ignored_columns == 1
    assert result.concentration == run(trades_csv(*REFERENCE)).concentration
    assert problems(trades_csv(*rows, header=header)) == [
        Problem("COLUMN_MISSING", column="symbol"),
        Problem("COLUMN_MISSING", column="fees"),
    ]
    repeated = trades_csv(GOOD + ",1", header=HEADER + ",fees")
    assert problems(repeated) == [Problem("COLUMN_REPEATED", column="fees")]


def test_net_flow_is_optional_unless_it_was_mapped() -> None:
    data = equity_csv("2026-01-01,100,0", "2026-01-02,110,5", header="date,equity,cash")
    assert check_equity(data, n_tried=1).ignored_columns == 1
    mapped = check_equity(data, n_tried=1, columns={"net_flow": "cash"})
    assert mapped.concentration.total == pytest.approx(0.05)
    with pytest.raises(CsvInvalid) as error:
        check_equity(data, n_tried=1, columns={"net_flow": "deposit"})
    assert error.value.problems == (Problem("COLUMN_MISSING", column="net_flow"),)


@pytest.mark.parametrize(
    ("data", "expected"),
    [
        (b"", Problem("FILE_EMPTY")),
        (b"\xef\xbb\xbf \r\n", Problem("FILE_EMPTY")),
        (trades_csv(), Problem("NO_ROWS")),
        (trades_csv(GOOD).decode().encode("utf-16"), Problem("NOT_UTF8")),
        (trades_csv(GOOD, 'A"B').replace(b'A"B', b'"A"B'), Problem("NOT_CSV", 3)),
        (b" " * (MAX_BYTES + 1), Problem("FILE_TOO_LARGE")),
    ],
)
def test_file_that_cannot_be_read(data: bytes, expected: Problem) -> None:
    assert problems(data) == [expected]


def test_size_limits() -> None:
    assert run(trades_csv(*[GOOD] * MAX_ROWS)).n_trades == MAX_ROWS
    assert problems(trades_csv(*[GOOD] * (MAX_ROWS + 1))) == [Problem("TOO_MANY_ROWS")]
    data = trades_csv(GOOD)
    assert run(data + b"\n" * (MAX_BYTES - len(data))).n_trades == 1


@pytest.mark.parametrize(
    ("column", "text", "code"),
    [
        ("symbol", "", "VALUE_MISSING"),
        ("side", "hold", "UNKNOWN_SIDE"),
        ("side", "", "VALUE_MISSING"),
        ("quantity", "abc", "NOT_A_NUMBER"),
        ("quantity", "1_000", "NOT_A_NUMBER"),
        ("quantity", "๑๐", "NOT_A_NUMBER"),
        ("quantity", "=1+1", "NOT_A_NUMBER"),
        ("quantity", "0", "NOT_POSITIVE"),
        ("quantity", "-5", "NOT_POSITIVE"),
        ("entry_price", "NaN", "NOT_FINITE"),
        ("entry_price", "-inf", "NOT_FINITE"),
        ("exit_price", "1e999", "NOT_FINITE"),
        ("exit_price", "0", "NOT_POSITIVE"),
        ("fees", "-0.01", "NEGATIVE"),
        ("fees", "", "VALUE_MISSING"),
        ("entry_time", "", "VALUE_MISSING"),
        ("exit_time", "2025-12-31", "EXIT_BEFORE_ENTRY"),
        ("exit_time", "02/01/2026", "INVALID_DATE"),
        ("exit_time", "2026-02-30", "INVALID_DATE"),
        ("exit_time", "20260102", "INVALID_DATE"),
        ("exit_time", "0001-01-01T00:00+14:00", "INVALID_DATE"),
        ("exit_time", "2567-02-29", "BUDDHIST_YEAR"),
        ("exit_time", "2400-01-01", "BUDDHIST_YEAR"),
        ("exit_time", "2026-01-02 10:00", "MIXED_TIME_FORMAT"),
    ],
)
def test_wrong_cell(column: str, text: str, code: Any) -> None:
    cells = GOOD.split(",")
    cells[TRADE_COLUMNS.index(column)] = text
    assert problems(trades_csv(GOOD, ",".join(cells))) == [Problem(code, 3, column)]


def test_every_wrong_row_is_reported() -> None:
    rows = [
        "A,long,2026-01-01,2026-01-02,1,000,10,11,1",
        "A,hold,2026-01-01,2026-01-02,x,-1,11,1",
        GOOD,
        "A,long,2026-01-03,2026-01-02,1,10,11,nan",
    ]
    assert problems(trades_csv(*rows)) == [
        Problem("WRONG_CELL_COUNT", 2),
        Problem("UNKNOWN_SIDE", 3, "side"),
        Problem("NOT_A_NUMBER", 3, "quantity"),
        Problem("NOT_POSITIVE", 3, "entry_price"),
        Problem("EXIT_BEFORE_ENTRY", 5, "exit_time"),
        Problem("NOT_FINITE", 5, "fees"),
    ]


def test_wrong_days() -> None:
    data = equity_csv(
        "2026-01-03,100,100",  # not the first day, so its flow counts
        "2026-01-01,100,100",
        "2026-01-03,100,0",
        "2026-01-04 10:00,100,0",
        "2569-01-05,100,0",
        "2026-01-06,0,0",
        "2026-01-07,100,",
    )
    assert problems(data, read_equity) == [
        Problem("FLOW_TOO_LARGE", 2, "net_flow"),
        Problem("DATE_REPEATED", 4, "date"),
        Problem("INVALID_DATE", 5, "date"),
        Problem("BUDDHIST_YEAR", 6, "date"),
        Problem("NOT_POSITIVE", 7, "equity"),
        Problem("VALUE_MISSING", 8, "net_flow"),
    ]
    with pytest.raises(CsvInvalid) as error:
        check_equity(equity_csv("2026-01-01,100,0"), n_tried=1)
    assert error.value.problems == (Problem("TOO_FEW_ROWS"),)


def test_flow_of_the_first_day_is_not_used() -> None:
    results = [
        check_equity(equity_csv(f"2026-01-01,100,{flow}", "2026-01-02,110,5"), n_tried=1)
        for flow in (0, 100, -7)
    ]
    assert results[0] == results[1] == results[2]


def test_times_with_an_offset_are_compared_in_utc() -> None:
    # 09:00+07:00 is 02:00Z, so this trade ends first although its text is later.
    early = "A,long,2026-01-01T00:00Z,2026-01-02T09:00+07:00,1,100,40,0"
    late = "A,long,2026-01-01T00:00Z,2026-01-02T08:00:00Z,1,100,160,0"
    rows = read_trades(trades_csv(late, early), None).rows
    assert [row.exit_price for row in rows] == [40, 160]
    backwards = "A,long,2026-01-02T03:00Z,2026-01-02T09:00+07:00,1,100,40,0"
    assert problems(trades_csv(backwards)) == [Problem("EXIT_BEFORE_ENTRY", 2, "exit_time")]
    no_offset = "A,long,2026-01-01 00:00,2026-01-02 09:00,1,100,40,0"
    assert problems(trades_csv(early, no_offset)) == [
        Problem("MIXED_TIME_FORMAT", 3, "entry_time"),
        Problem("MIXED_TIME_FORMAT", 3, "exit_time"),
    ]


def test_numbers_that_no_float_can_hold() -> None:
    huge = "A,long,2026-01-01,2026-01-02,1e200,1e200,2e200,0"
    with pytest.raises(CsvInvalid) as error:
        run(trades_csv(huge))
    assert error.value.problems == (Problem("NOT_COMPUTABLE"),)
    growing = equity_csv(*(f"2026-01-0{day},1e{40 * day},0" for day in range(1, 8)))
    with pytest.raises(CsvInvalid):
        check_equity(growing, n_tried=1)
    # Fine in the file, but the rounds that draw the large gains again and again are not.
    steps = [10] * 15 + [-10] * 15
    powers = np.cumsum([-150, *steps * 5])
    first = date(2015, 1, 1)
    rows = [f"{first + timedelta(days=day)},1e{power}" for day, power in enumerate(powers)]
    with pytest.raises(CsvInvalid) as error:
        check_equity(equity_csv(*rows, header="date,equity"), n_tried=1)
    assert error.value.problems == (Problem("NOT_COMPUTABLE"),)


# Privacy


def test_values_never_leave_the_file(caplog: pytest.LogCaptureFixture, capsys: Any) -> None:
    secret = "SECRET777"
    cells = GOOD.split(",")
    files = [
        trades_csv(",".join([*cells[:place], secret, *cells[place + 1 :]]))
        for place in range(1, len(cells))
    ]
    files += [
        trades_csv(GOOD, header=HEADER.replace("fees", secret)),
        trades_csv(GOOD) + secret.encode() + b"\xff",
        trades_csv(GOOD) + b'"' + secret.encode(),
        trades_csv(secret),
    ]
    with caplog.at_level(logging.DEBUG):
        for data in files:
            with pytest.raises(CsvInvalid) as error:
                run(data)
            shown = [str(error.value), repr(error.value), repr(error.value.problems)]
            assert not any(secret in text for text in shown)
            # The errors of the parsers have the value, so they must not come along.
            assert error.value.__cause__ is None and error.value.__context__ is None
        result = run(trades_csv(GOOD.replace("A,", f"{secret},", 1)))
    assert secret not in json.dumps(result.as_dict(), allow_nan=False)
    assert not caplog.records
    assert capsys.readouterr() == ("", "")


@pytest.mark.parametrize("text", ["=1+1", "+cmd", "-cmd", "@SUM(A1)"])
def test_formulas_are_only_text(text: str) -> None:
    assert run(trades_csv(GOOD.replace("A,", f"{text},", 1))) == run(trades_csv(GOOD))


# Options


@pytest.mark.parametrize(
    "options",
    [
        {"initial_capital": 0},
        {"initial_capital": math.inf},
        {"n_tried": 0},
        {"seed": -1},
        {"extra_cost_bps": -1},
        {"extra_cost_bps": math.nan},
        {"extra_cost_bps": 501},
        {"drawdown_level": 0},
        {"drawdown_level": -1},
        {"columns": {"price": "Price"}},
        {"columns": {"fees": "quantity"}},
    ],
)
def test_wrong_options(options: dict[str, Any]) -> None:
    with pytest.raises(ValueError) as error:
        run(trades_csv(GOOD), **options)
    assert not isinstance(error.value, CsvInvalid)


# Texts, samples and speed

FORMATS = {
    "",
    "number",
    "number, ::percent .0",
    "number, ::percent .00",
    "number, ::.00",
    "number, ::.0",
}


def arguments(text: str) -> set[str]:
    """The arguments of an ICU message. Fails for a form that the web app does not expect."""
    names = set()
    select = re.compile(r"\{(\w+), select, (?:trades|closing_days) \{[^{}]+\} other \{[^{}]+\}\}")
    names.update(select.findall(text))
    text = select.sub("", text)
    for name, form in re.findall(r"\{(\w+)(?:, ([^{}]+))?\}", text):
        assert form in FORMATS, form
        names.add(name)
    assert not re.search(r"[{}]", re.sub(r"\{[^{}]+\}", "", text)), text
    return names


def load(language: str) -> dict[str, Any]:
    content = json.loads((WEB / f"messages/{language}.json").read_text(encoding="utf-8"))
    messages: dict[str, Any] = content["tradecheck"]
    return messages


@pytest.mark.parametrize("language", ["th", "en"])
def test_every_key_has_a_text_with_its_arguments(language: str) -> None:
    messages = load(language)
    assert set(messages) == {"verdicts", "reasons", "answers", "limitations", "notes", "problems"}
    reasons = {f"tradecheck.reasons.{key}": parts for key, parts in messages["reasons"].items()}
    assert set(reasons) == set(REASONS)
    for key, parts in reasons.items():
        assert list(parts) == ["what", "meaning", "required"], key
        assert set().union(*(arguments(text) for text in parts.values())) == REASONS[key], key
    answers = {
        f"tradecheck.answers.{question}.{case}": arguments(text)
        for question, cases in messages["answers"].items()
        for case, text in cases.items()
    }
    assert answers == ANSWERS
    assert {
        f"tradecheck.limitations.{key}": arguments(text)
        for key, text in messages["limitations"].items()
    } == LIMITATIONS
    assert {
        f"tradecheck.notes.{key}": arguments(text) for key, text in messages["notes"].items()
    } == NOTES
    assert set(messages["problems"]) == set(CODES)
    assert set(messages["verdicts"]) == {"INCONCLUSIVE", "NO_EVIDENCE", "EVIDENCE_FOUND"}
    assert not any(arguments(text) for text in messages["problems"].values())
    assert all(text.strip() for text in messages["problems"].values())


def test_message_needs_its_arguments() -> None:
    with pytest.raises(ValueError, match="needs"):
        Message("tradecheck.reasons.no_dsr")


def test_samples() -> None:
    trades = (WEB / "public/samples/trades.csv").read_bytes()
    assert run(trades).verdict == "EVIDENCE_FOUND"
    assert run(trades, n_tried=20).verdict == "NO_EVIDENCE"
    equity = check_equity((WEB / "public/samples/equity.csv").read_bytes(), n_tried=1)
    assert (equity.verdict, equity.n_days) == ("NO_EVIDENCE", 250)
    assert equity.concentration.total > 0


def test_speed() -> None:
    run(trades_with(noise(60)))  # the first call also imports `arch`
    data = trades_with(noise(MAX_ROWS))
    start = time.perf_counter()
    run(data)
    assert time.perf_counter() - start < 2

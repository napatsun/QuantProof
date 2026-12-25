"""Ratios of one company from its report and its price (spec 06, section 3). No database here."""

import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date, timedelta
from itertools import pairwise
from typing import Any

WAITING = "SHARES_WAIT_FOR_APPROVAL"  # a warning of the report, see its `hold`

type Json = dict[str, Any]

BETA_RETURNS = 252
YIELD_DAYS = timedelta(days=365)
MISMATCH, MISMATCH_PART = 0.002, 0.15  # of the price, and of the larger yield (the owner's choice)
CENT_ERROR = 0.01 / math.sqrt(12)  # the standard error of a price that is rounded to cents
CENT_ERRORS = 4  # a smaller difference can be rounding
SURE_ERRORS = CENT_ERRORS + 2  # a larger one is found in nearly all cases


@dataclass(frozen=True)
class Price:
    day: date
    close: float
    flagged: bool = False


@dataclass(frozen=True)
class Change:
    """A split, a stock dividend or a spin-off. A 4-for-1 split has the ratio 4."""

    type: str
    ex_date: date
    ratio: float


@dataclass(frozen=True)
class Payment:
    ex_date: date
    amount: float
    currency: str = "USD"


@dataclass(frozen=True)
class Listing:
    """One symbol of a company."""

    symbol: str
    report: Mapping[str, Any] | None
    """The newest row of `fundamentals`."""
    price: Price | None
    changes: Sequence[Change] = ()


@dataclass
class Values:
    columns: dict[str, float | None] = field(default_factory=dict)
    notes: dict[str, Json] = field(default_factory=dict)

    def empty(self, column: str, reason: str) -> None:
        self.columns[column] = None
        self.notes[column] = {"empty": reason}

    def put(self, column: str, value: float, *warnings: Sequence[Json]) -> None:
        self.columns[column] = value
        found: list[Json] = []
        for part in warnings:
            found += [warning for warning in part if warning not in found]
        if found:
            self.notes[column] = {"warnings": found}


PRICE_FLAGGED: Json = {"code": "PRICE_FLAGGED", "args": {}}
DIVIDEND_MISMATCH: Json = {"code": "DIVIDEND_MISMATCH", "args": {}}


@dataclass(frozen=True)
class _Part:
    """The class of one symbol, or the reason why its value is not known."""

    value: float | None = None
    reason: str | None = None


def ratios(company: Sequence[Listing]) -> dict[str, Values]:
    """The values of each symbol of one company. The listings are all of its symbols we have."""
    company = sorted(company, key=lambda listing: listing.symbol)  # the sum has the same last digit
    classes = {listing.symbol: _class_value(listing) for listing in company}
    result = {}
    for listing in company:
        values = result[listing.symbol] = Values()
        flagged = _flagged([listing])
        own = classes[listing.symbol]
        if own.value is None:
            values.empty("class_market_cap", own.reason or "NO_REPORT")
        else:
            values.put("class_market_cap", own.value, _warnings(listing, "class_shares"), flagged)
        whole = _whole(listing, company, classes)
        all_flagged = _flagged(company)
        if whole.value is None:
            values.empty("market_cap", whole.reason or "NO_REPORT")
        else:
            shares = [_warnings(one, "shares_outstanding") for one in company]
            values.put("market_cap", whole.value, *shares, all_flagged)
        _price_to_earnings(values, listing, flagged)
        _price_to_book(values, listing, whole, all_flagged)
    return result


def share_factor(report: Mapping[str, Any], price: Price, changes: Sequence[Change]) -> _Part:
    """How many shares there are now for each one in the report (splits after the report)."""
    counted, filed = report["shares_as_of"] or report["as_of"], report["filed_at"]
    factor = 1.0
    for change in sorted(changes, key=lambda change: change.ex_date):
        if not counted <= change.ex_date <= price.day:
            continue
        if change.type == "stock_dividend":
            return _Part(reason="STOCK_DIVIDEND_UNCLEAR")
        if change.type == "split":
            if filed is None or change.ex_date <= filed:
                return _Part(reason="SPLIT_UNCLEAR")
            factor *= change.ratio
    return _Part(factor)


def _class_value(listing: Listing, column: str = "class_shares") -> _Part:
    report, price = listing.report, listing.price
    if report is None:
        return _Part(reason="NO_REPORT")
    if report[column] is None:
        return _Part(reason=_reason(report, column))
    if price is None:
        return _Part(reason="NO_PRICE")
    if reason := _changed_since_approval(listing, column):
        return _Part(reason=reason)
    factor = share_factor(report, price, listing.changes)
    if factor.value is None:
        return factor
    return _Part(report[column] * factor.value * price.close)


def _changed_since_approval(listing: Listing, column: str) -> str | None:
    """While a new count waits, that of the last approval is used. A split since the day of that
    cover makes it wrong, and it is not known if the day of the approval saw it."""
    assert listing.price is not None  # noqa: S101 - the caller checked it
    for warning in _warnings(listing, column):
        if warning["code"] != WAITING:
            continue
        first = date.fromisoformat(warning["args"]["as_of"])
        for change in listing.changes:
            if change.type != "spin_off" and first <= change.ex_date <= listing.price.day:
                return "SPLIT_AFTER_APPROVAL"
    return None


def _whole(listing: Listing, company: Sequence[Listing], classes: Mapping[str, _Part]) -> _Part:
    if len(company) == 1:
        return _class_value(listing, "shares_outstanding")
    own = _class_value(listing, "shares_outstanding")
    if own.value is None:
        return own
    if any(one.price is None or one.price.day != _day(listing) for one in company):
        return _Part(reason="OTHER_CLASS_PRICE_MISSING")
    parts = [classes[one.symbol] for one in company]
    failed = next((part for part in parts if part.value is None), None)
    return failed or _Part(math.fsum(part.value or 0 for part in parts))


def _day(listing: Listing) -> date | None:
    return listing.price.day if listing.price else None


def _price_to_earnings(values: Values, listing: Listing, flagged: list[Json]) -> None:
    report, price = listing.report, listing.price
    if reason := _no_ratio(listing, "pe_ttm"):
        values.empty("pe_ttm", reason)
        return
    assert report is not None and price is not None  # noqa: S101 - checked in _no_ratio
    earnings = report["eps_ttm"]
    if earnings is None:
        values.empty("pe_ttm", _reason(report, "eps_ttm"))
    elif earnings <= 0:
        values.empty("pe_ttm", "EPS_NOT_POSITIVE")
    else:
        factor = share_factor(report, price, listing.changes)
        if factor.value is None:
            values.empty("pe_ttm", factor.reason or "SPLIT_UNCLEAR")
        else:
            warnings = _warnings(listing, "eps_ttm"), _warnings(listing, "pe_ttm")
            values.put("pe_ttm", price.close / (earnings / factor.value), *warnings, flagged)


def _price_to_book(values: Values, listing: Listing, whole: _Part, flagged: list[Json]) -> None:
    report = listing.report
    if reason := _no_ratio(listing, "pb"):
        values.empty("pb", reason)
    elif whole.value is None:
        values.empty("pb", whole.reason or "NO_REPORT")
    else:
        assert report is not None  # noqa: S101 - checked in _no_ratio
        equity = report["common_equity"]
        if equity is None:
            values.empty("pb", _reason(report, "common_equity"))
        elif equity <= 0:
            values.empty("pb", "EQUITY_NOT_POSITIVE")
        else:
            values.put("pb", whole.value / equity, _warnings(listing, "pb"), flagged)


def _no_ratio(listing: Listing, column: str) -> str | None:
    """Why the price must not be compared with the report at all."""
    report, price = listing.report, listing.price
    if report is None:
        return "NO_REPORT"
    if reason := report["notes"].get(column, {}).get("empty"):
        return str(reason)
    if price is None:
        return "NO_PRICE"
    left = any(
        change.type == "spin_off" and report["as_of"] < change.ex_date <= price.day
        for change in listing.changes
    )
    return "SPIN_OFF_AFTER_REPORT" if left else None  # the report still has that company in it


def _reason(report: Mapping[str, Any], column: str) -> str:
    return str(report["notes"].get(column, {}).get("empty") or "NO_VALUE")


def _warnings(listing: Listing, column: str) -> list[Json]:
    notes = listing.report["notes"] if listing.report else {}
    found: list[Json] = notes.get(column, {}).get("warnings", [])
    return found


def _flagged(company: Sequence[Listing]) -> list[Json]:
    return [PRICE_FLAGGED] if any(one.price and one.price.flagged for one in company) else []


# --- Without the report


def beta(stock: Mapping[date, float], market: Mapping[date, float]) -> float | None:
    """From the last 252 returns between days on which both have a price, or None."""
    days = sorted(stock.keys() & market.keys())[-BETA_RETURNS - 1 :]
    if len(days) <= BETA_RETURNS:
        return None
    pairs = list(pairwise(days))
    ours = [stock[after] / stock[before] - 1 for before, after in pairs]
    theirs = [market[after] / market[before] - 1 for before, after in pairs]
    our_mean, their_mean = math.fsum(ours) / len(ours), math.fsum(theirs) / len(theirs)
    variance = math.fsum((there - their_mean) ** 2 for there in theirs)
    if variance == 0:
        return None
    both = zip(ours, theirs, strict=True)
    return math.fsum((our - our_mean) * (there - their_mean) for our, there in both) / variance


AS_PAID, ADJUSTED = "AS_PAID", "ADJUSTED"


def dividend_yield(
    price: Price, payments: Sequence[Payment], changes: Sequence[Change], basis: str | None
) -> _Part:
    """The dividends of the last 365 days for one share of today.

    `basis` says how the source writes a dividend from before a split. None: it is not clear, and
    then a company with a split in this time has no yield.
    """
    first = price.day - YIELD_DAYS
    if basis is None and any(
        change.type == "split" and first < change.ex_date <= price.day for change in changes
    ):
        return _Part(reason="SPLIT_DIVIDEND_UNCLEAR")
    total = []
    for payment in payments:
        if not first < payment.ex_date <= price.day:
            continue
        if payment.currency.strip() != "USD":
            return _Part(reason="DIVIDEND_CURRENCY")
        later = [
            change
            for change in changes
            if change.type in ("split", "stock_dividend")
            and payment.ex_date <= change.ex_date <= price.day
        ]
        if any(change.type == "stock_dividend" for change in later):
            return _Part(reason="STOCK_DIVIDEND_UNCLEAR")
        if any(change.ex_date == payment.ex_date for change in later):  # which one came first?
            return _Part(reason="SPLIT_DIVIDEND_UNCLEAR")
        factor = math.prod(change.ratio for change in later)
        total.append(payment.amount / factor if basis == AS_PAID else payment.amount)
    return _Part(math.fsum(total) / price.close)


NOT_POSSIBLE = "DIVIDEND_CHECK_NOT_POSSIBLE"


def check_dividends(
    price: Price,
    prices: Mapping[date, tuple[float, float]],
    payments: Sequence[Payment],
    changes: Sequence[Change],
    basis: str | None,
) -> str | None:
    """Do the adjusted prices say that the dividends of the last 365 days are other ones?

    Returns "DIVIDEND_MISMATCH" if they do. Returns NOT_POSSIBLE if the prices are so low that
    rounding could hide the loss of half of the dividends. None: nothing is wrong.

    `prices` has `close` and `adj_close` of each day. The part `adj_close / close` grows on an
    ex-date by the dividend. It also changes on the day of a spin-off or a stock dividend, so that
    day is left out on both sides, with a cash dividend of the same day.
    """
    first = price.day - YIELD_DAYS
    days = sorted(day for day in prices if day <= price.day)
    pairs = [(before, after) for before, after in pairwise(days) if after > first]
    others = [change.ex_date for change in changes if change.type != "split"]
    left_out = [pair for pair in pairs if any(pair[0] < day <= pair[1] for day in others)]
    kept = [
        payment
        for payment in payments
        if not any(before < payment.ex_date <= after for before, after in left_out)
    ]
    ours = dividend_yield(price, kept, changes, basis).value
    if ours is None:
        return None
    used = [pair for pair in pairs if pair not in left_out]
    theirs = _yield_from_prices(price, prices, used)
    error = _rounding_error(prices, used) / price.close
    apart, larger = abs(ours - theirs), max(ours, theirs)
    if apart > max(MISMATCH, MISMATCH_PART * larger, CENT_ERRORS * error):
        return "DIVIDEND_MISMATCH"
    pays = ours > 0 or theirs > MISMATCH
    return NOT_POSSIBLE if pays and SURE_ERRORS * error >= larger / 2 else None


def _yield_from_prices(
    price: Price, prices: Mapping[date, tuple[float, float]], pairs: Sequence[tuple[date, date]]
) -> float:
    found = []
    for before, after in pairs:
        (close, adjusted), (new_close, new_adjusted) = prices[before], prices[after]
        # Never only the positive ones: rounded prices go up and down, and the sum removes that.
        found.append(close * (1 - (adjusted / close) / (new_adjusted / new_close)))
    return math.fsum(found) / price.close


def _rounding_error(
    prices: Mapping[date, tuple[float, float]], pairs: Sequence[tuple[date, date]]
) -> float:
    """The standard error, in money, of the sum of all pairs if the prices are rounded to cents.

    A wrong part of one day is in the pair before it and in the pair after it, and nearly cancels.
    After the last ex-date both prices are the same number, so there is no error.
    """
    last = max(
        (day for day, (close, adjusted) in prices.items() if close != adjusted), default=None
    )
    weights: dict[date, float] = defaultdict(float)
    for before, after in pairs:
        close = prices[before][0]
        weights[before] -= close
        weights[after] += close
    return CENT_ERROR * math.sqrt(
        math.fsum(
            weight**2 * (1 / prices[day][0] ** 2 + 1 / prices[day][1] ** 2)
            for day, weight in weights.items()
            if last is not None and day <= last
        )
    )

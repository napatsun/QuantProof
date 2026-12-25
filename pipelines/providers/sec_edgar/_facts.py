"""The four values of decision 0006 from the numbers that a company filed.

`companyfacts` has only facts that "apply to the entire filing entity", so a number that a company
gives per share class is not there. `fy` and `fp` of a fact describe the filing, not the period of
the number: a 10-K also repeats older years. Periods are therefore matched by their dates.
"""

import re
from collections.abc import Iterable
from datetime import date, timedelta
from typing import Any

type Json = dict[str, Any]
# A period is (start, end). Its facts are in the order of filing: the last one is in force.
type Period = tuple[date, date]
type Periods = dict[Period, list[Json]]

# The names that companies use for what we need. The first one with a fresh number is taken.
COVER_SHARES = "EntityCommonStockSharesOutstanding"
BALANCE_SHARES = ("CommonStockSharesOutstanding",)
WEIGHTED_SHARES = (
    "WeightedAverageNumberOfDilutedSharesOutstanding",
    "WeightedAverageNumberOfShareOutstandingBasicAndDiluted",
    "WeightedAverageNumberOfSharesOutstandingBasic",
)
BASIC_SHARES = (WEIGHTED_SHARES[2], WEIGHTED_SHARES[1], WEIGHTED_SHARES[0])
EPS_UNIT = "USD/shares"
EPS_DILUTED = (
    "EarningsPerShareDiluted",
    "EarningsPerShareBasicAndDiluted",
    "IncomeLossFromContinuingOperationsPerDilutedShare",
)
EPS_BASIC = ("EarningsPerShareBasic",)
EQUITY = (
    "StockholdersEquity",
    "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest",
)
DEBT_ALL = ("DebtLongtermAndShorttermCombinedAmount", "DebtAndCapitalLeaseObligations")
DEBT_LONG_TERM = (
    "LongTermDebt",
    "LongTermDebtAndCapitalLeaseObligationsIncludingCurrentMaturities",
)
DEBT_NONCURRENT = ("LongTermDebtNoncurrent", "LongTermDebtAndCapitalLeaseObligations")
DEBT_CURRENT = (
    "DebtCurrent",
    "LongTermDebtCurrent",
    "LongTermDebtAndCapitalLeaseObligationsCurrent",
)
DEBT_SHORT = ("ShortTermBorrowings", "CommercialPaper", "OtherShortTermBorrowings")
DEBT_OTHER = (
    *DEBT_SHORT,
    "SeniorNotes",
    "SeniorLongTermNotes",
    "NotesPayable",
    "LongTermNotesPayable",
    "UnsecuredDebt",
    "SecuredDebt",
    "LoansPayable",
    "LineOfCredit",
    "LongTermLineOfCredit",
    "ConvertibleNotesPayable",
    "SubordinatedDebt",
    "JuniorSubordinatedNotes",
    "OtherLongTermDebt",
    "DebtInstrumentCarryingAmount",
)
DEBT_KNOWN = {*DEBT_ALL, *DEBT_LONG_TERM, *DEBT_NONCURRENT, *DEBT_CURRENT, *DEBT_OTHER}
ONE_NUMBER, LONG_TERM, TWO_PARTS = "one number", "long-term debt", "two parts"
DEBT_WHOLE = (ONE_NUMBER, LONG_TERM, TWO_PARTS)  # the formulas that can be complete
CLASS_RATE = "CommonStockConversionRate"  # V reports it for each class and quarter
JOIN_USD = ("NetIncomeLoss", "StockholdersEquity", "Assets")
PREFERRED = (
    "PreferredStockValue",
    "PreferredStockValueOutstanding",
    "PreferredStockIncludingAdditionalPaidInCapitalNetOfDiscount",
    "PreferredStockIncludingAdditionalPaidInCapital",
)
UNAMORTIZED = (
    "DebtInstrumentUnamortizedDiscountPremiumAndDebtIssuanceCostsNet",
    "DebtInstrumentUnamortizedDiscountPremiumNet",
)
PREFERRED_SHARES = ("PreferredStockSharesOutstanding", "PreferredStockSharesIssued")
PREFERRED_DIVIDENDS = (
    "PreferredStockDividendsIncomeStatementImpact",
    "PreferredStockDividendsAndOtherAdjustments",
    "DividendsPreferredStock",
)
COMMON_INCOME = (
    "NetIncomeLossAvailableToCommonStockholdersBasic",
    "NetIncomeLossAvailableToCommonStockholdersDiluted",
)
MINORITY_INCOME = "NetIncomeLossAttributableToNoncontrollingInterest"
MINORITY = "MinorityInterest"  # in equity, by its definition
OTHER_MINORITY = "OtherMinorityInterests"  # the name does not say where it is shown
REDEEMABLE = (  # shown between debt and equity, so never in a total of equity
    "RedeemableNoncontrollingInterestEquityCarryingAmount",
    "RedeemableNoncontrollingInterestEquityCommonCarryingAmount",
)
ISSUED_SHARES = "CommonStockSharesIssued"
TREASURY_SHARES = ("TreasuryStockCommonShares", "TreasuryStockShares")
DEBT_LIKE = re.compile(
    r"Debt|Borrowing|Notes|LoansPayable|CommercialPaper|LineOfCredit|AdvancesFromFederalHomeLoan"
)
NOT_DEBT = re.compile(
    r"Securities|Receivable|FairValue|FaceAmount|Unamortized|Issuance|Maturit|Capacity|Interest"
    r"|Discount|Premium|AvailableForSale|HeldToMaturity|Collateral|Allowance|Gain|Tax|Investment"
    r"|OtherThanLongterm|Expire|AssetsCarrying|AndEquity|RepurchaseAmount|NotSubjectToMaster|ByBranch"
)
SPLIT_RATIOS = (1.5, *range(2, 51))
SPLIT = 1.4  # the share count of the same period changed this many times: a split, not a buyback
SAME_PERIOD = timedelta(days=10)


def rows(company: Json, name: str, unit: str) -> list[Json]:
    """The facts of one name from 10-K and 10-Q filings, the oldest filing first."""
    found = [
        fact
        for group in ("us-gaap", "dei")
        for fact in company["facts"].get(group, {}).get(name, {}).get("units", {}).get(unit, [])
        if fact.get("form", "").startswith(("10-K", "10-Q"))
    ]
    return sorted(found, key=lambda fact: fact["filed"])


def is_fresh(end: str, since: date) -> bool:
    """`since` follows from the newest report that the company filed, not from the age."""
    return end >= str(since)


def newest(company: Json, names: Iterable[str], unit: str, since: date) -> tuple[str, Json] | None:
    """The first name with a fresh number, or the least old one.

    Of the numbers with the last end, the last filing and then the shortest period wins.
    """
    best = None
    for name in names:
        found = rows(company, name, unit)
        if not found:
            continue
        fact = max(found, key=lambda fact: (fact["end"], fact["filed"], fact.get("start", "")))
        if is_fresh(fact["end"], since):
            return name, fact
        if best is None or fact["end"] > best[1]["end"]:
            best = name, fact
    return best


def state(found: tuple[str, Json] | None, since: date) -> str:
    if found is None:
        return "missing"
    return "ok" if is_fresh(found[1]["end"], since) else "old"


def moved(before: float, after: float, times: float) -> bool:
    """The number changed by this many times or more, up or down."""
    if before <= 0 or after <= 0:
        return before != after
    return max(before / after, after / before) >= times


def fresh_value(company: Json, names: Iterable[str], unit: str, since: date) -> float | None:
    found = newest(company, names, unit, since)
    return found[1]["val"] if found and state(found, since) == "ok" else None


def periods(company: Json, name: str, unit: str) -> Periods:
    result: Periods = {}
    for fact in rows(company, name, unit):
        if "start" in fact:
            key = date.fromisoformat(fact["start"]), date.fromisoformat(fact["end"])
            result.setdefault(key, []).append(fact)
    return result


def days(period: Period) -> int:
    return (period[1] - period[0]).days


def near(one: date, other: date) -> bool:
    return abs((one - other).days) <= 10  # years of 52 or 53 weeks do not end on the same day


def last_twelve_months(found: Periods) -> Json:
    """Year + this year to date - the same months of last year, or why that is not possible.

    A 10-Q has the quarter and the year to date with the same end, so the start decides.
    """
    years = [period for period in found if 350 <= days(period) <= 380]
    if not years:
        return {"reason": "no full year"}
    year = max(years, key=lambda period: period[1])
    end = max(period[1] for period in found if days(period) >= 80)
    if end == year[1]:
        return {"end": end, "used": [year], "value": found[year][-1]["val"], "method": "10-K"}
    now = [p for p in found if p[1] == end and near(p[0], year[1] + timedelta(days=1))]
    if not now:
        return {"reason": "no year to date after the last full year", "end": end}
    to_date = max(now, key=days)
    before = [
        p
        for p in found
        if near(p[0], to_date[0] - timedelta(days=365))
        and near(p[1], to_date[1] - timedelta(days=365))
    ]
    if not before:
        return {"reason": "no same months of last year", "end": end}
    prior = max(before, key=lambda p: found[p][-1]["filed"])
    value = found[year][-1]["val"] + found[to_date][-1]["val"] - found[prior][-1]["val"]
    return {"end": end, "used": [year, to_date, prior], "value": value, "method": "10-K and 10-Q"}


def eps_periods(company: Json, names: Iterable[str]) -> Periods:
    """The periods of all names. A period that has several names takes the first one.

    Some companies use one name in the 10-K and another in the 10-Q.
    """
    found: Periods = {}
    for name in names:
        for period, facts in periods(company, name, EPS_UNIT).items():
            found.setdefault(period, facts)
    return found


def split_ratio(before: float, after: float) -> float | None:
    """A usual ratio such as 4 or 1/3, or None when the change is something else."""
    change = after / before
    for ratio in SPLIT_RATIOS:
        for exact in (ratio, 1 / ratio):
            if abs(change / exact - 1) <= 0.01:
                return exact
    return None


def shares_facts(company: Json, since: date) -> Json:
    found = newest(company, [COVER_SHARES], "shares", since)
    if found and found[1]["val"] <= 0:
        found = None
    fresh = state(found, since)
    treasury = newest(company, TREASURY_SHARES, "shares", since)
    return {
        "state": fresh,
        "treasury_as_of": treasury[1]["end"] if treasury else None,
        "value": fresh_value(company, [COVER_SHARES], "shares", since),
        "as_of": found[1]["end"] if found and fresh == "ok" else None,
        "basic": fresh_value(company, BASIC_SHARES, "shares", since),
        "balance": fresh_value(company, BALANCE_SHARES, "shares", since),
        "issued": fresh_value(company, [ISSUED_SHARES], "shares", since),
        "treasury": fresh_value(company, TREASURY_SHARES, "shares", since),
    }


def debt_facts(company: Json, since: date) -> Json:
    """Which formula for debt is possible. Nothing found is never the same as a reported zero."""

    def fresh(names: Iterable[str]) -> tuple[str, Json] | None:
        found = newest(company, names, "USD", since)
        return found if state(found, since) == "ok" else None

    everything, long_term = fresh(DEBT_ALL), fresh(DEBT_LONG_TERM)
    noncurrent, current = fresh(DEBT_NONCURRENT), fresh(DEBT_CURRENT)
    others = [pair for name in DEBT_OTHER if (pair := fresh([name]))]
    used: list[tuple[str, Json]] = []
    if everything:
        path, used = ONE_NUMBER, [everything]
    elif long_term:
        path, used = LONG_TERM, [long_term]
    elif noncurrent and current and noncurrent[1]["end"] == current[1]["end"]:
        path, used = TWO_PARTS, [noncurrent, current]
    elif noncurrent:
        path, used = "NONCURRENT_ONLY", [noncurrent]
    elif current or others:
        path, used = "OTHER_NAMES_ONLY", others + ([current] if current else [])
    else:
        every = (*DEBT_ALL, *DEBT_LONG_TERM, *DEBT_NONCURRENT, *DEBT_CURRENT, *DEBT_OTHER)
        path = "ONLY_OLD_NUMBERS" if newest(company, every, "USD", since) else "NOT_FOUND"
    short = fresh(DEBT_SHORT)
    day = used[0][1]["end"] if used else ""
    lines = {}
    for name in company["facts"].get("us-gaap", {}):
        if name in DEBT_KNOWN or (DEBT_LIKE.search(name) and not NOT_DEBT.search(name)):
            same = [f for f in rows(company, name, "USD") if "start" not in f and f["end"] == day]
            if same:
                lines[name] = same[-1]["val"]
    return {
        "path": path,
        "value": sum(fact["val"] for _, fact in used) if used else None,
        "short": short[1]["val"] if short and short[1]["end"] == day else None,
        "lines": lines,
        "unamortized": fresh_value(company, UNAMORTIZED, "USD", since),
    }


def same_day(company: Json, name: str, unit: str, day: str) -> float | None:
    """The number of exactly this day, from the last filing that has it."""
    found = [f for f in rows(company, name, unit) if "start" not in f and f["end"] == day]
    return found[-1]["val"] if found else None


def common_facts(company: Json, since: date) -> Json:
    """What of the equity and of the income belongs to others than the common shareholders."""

    def year(names: Iterable[str]) -> float | None:
        for name in names:
            found = last_twelve_months(periods(company, name, "USD"))
            if "value" in found and is_fresh(str(found["end"]), since):
                return float(found["value"])
        return None

    def reported(name: str) -> bool:
        return any(is_fresh(f["end"], since) and f["val"] for f in rows(company, name, "USD"))

    values = [fresh_value(company, [name], "USD", since) for name in PREFERRED]
    parent, everybody = (fresh_value(company, [name], "USD", since) for name in EQUITY)
    return {
        "preferred": max((value for value in values if value is not None), default=None),
        "preferred_shares": fresh_value(company, PREFERRED_SHARES, "shares", since),
        "dividends": year(PREFERRED_DIVIDENDS),
        "common_income": year(COMMON_INCOME),
        "income": year(["NetIncomeLoss"]),
        "all_income": year(["ProfitLoss"]),
        "minority_income": year([MINORITY_INCOME]),
        "minority": any(map(reported, (MINORITY_INCOME, MINORITY, OTHER_MINORITY, *REDEEMABLE)))
        or (parent is not None and everybody is not None and parent != everybody),
    }


def eps_facts(company: Json, since: date) -> Json:
    """EPS of 12 months on the basis after a split, or a state that is not `ok`."""
    fresh = []
    for names in (EPS_DILUTED, EPS_BASIC):
        found = eps_periods(company, names)
        ttm = last_twelve_months(found) if found else {}
        if "value" in ttm and is_fresh(str(ttm["end"]), since):
            fresh.append((found, ttm))
    if not fresh:
        return {"state": "missing"}
    found, ttm = fresh[0]
    shares = next((s for n in WEIGHTED_SHARES if (s := periods(company, n, "shares"))), {})
    split = [
        p
        for p in ttm["used"]
        if p in shares and moved(shares[p][0]["val"], shares[p][-1]["val"], SPLIT)
    ]
    if len(ttm["used"]) == 3:
        year, _, prior = ttm["used"]
        # Last year's months are on the new basis, the full year is still on the old one.
        if (
            prior in split
            and year in shares
            and moved(shares[year][-1]["val"], shares[prior][-1]["val"], SPLIT)
        ):
            ratio = split_ratio(shares[prior][0]["val"], shares[prior][-1]["val"])
            if ratio is None:  # not a usual ratio: no value instead of a wrong one
                return {"state": "missing"}
            ttm["value"] += found[year][-1]["val"] * (1 / ratio - 1)
    changes = {}
    for period in ttm["used"]:
        before, after = found[period][0]["val"], found[period][-1]["val"]
        ratio = 1.0
        if period in split:
            ratio = split_ratio(shares[period][0]["val"], shares[period][-1]["val"]) or 1.0
        if before and abs(after * ratio / before - 1) > 0.10:
            if any(abs(after * scale / before - 1) < 0.02 for scale in (1e3, 1e6)):
                continue  # the first report had the wrong unit, the last one is used
            changes[f"{period[0]} {period[1]}"] = [before, after, ratio]
    return {"state": "ok", "value": ttm["value"], "changes": changes}


def measure(company: Json, since: date) -> Json:
    equity = newest(company, EQUITY, "USD", since)
    fresh = state(equity, since)
    return {
        "shares": shares_facts(company, since),
        "eps": eps_facts(company, since),
        "equity": {
            "state": fresh,
            "name": equity[0] if equity and fresh == "ok" else None,
            "end": equity[1]["end"] if equity and fresh == "ok" else None,
            "value": equity[1]["val"] if equity and fresh == "ok" else None,
        },
        "debt": debt_facts(company, since),
        "common": common_facts(company, since),
    }

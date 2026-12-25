"""The rules that the owner chose in decision 0006.

A value that breaks a rule is empty and has a reason, which is a code. No value is replaced by an
estimate, an older one or 0.
"""

import math
import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from datetime import date, datetime
from itertools import combinations

from app.db.approvals import SYSTEM, Approval, Decisions

from pipelines.providers.sec_edgar._cover import CLASSES, Cover
from pipelines.providers.sec_edgar._facts import (
    DEBT_ALL,
    DEBT_CURRENT,
    DEBT_LONG_TERM,
    DEBT_NONCURRENT,
    DEBT_SHORT,
    DEBT_WHOLE,
    EQUITY,
    Json,
)
from pipelines.providers.sec_edgar._reports import plain

type Row = dict[str, str]  # of a file in data/reference

FAR = 0.10  # from the average of the quarter
CLOSE = 0.01  # to the average, for a count that nobody has looked at
MOVED = 0.05  # from the cover of the last approval
WAITING = "SHARES_WAIT_FOR_APPROVAL"
ROUNDING = 1e6  # dollars: two lines of one report are rounded to a million at most
SHORT = (
    *DEBT_SHORT,
    "ShortTermBankLoansAndNotesPayable",
    "ShortTermNonBankLoansAndNotesPayable",
)
DOUBTFUL = re.compile(
    r"Current$|LineOfCredit|SecuredDebt$|SecuredBorrowings|LoansPayable|NotesPayable$"
    r"|Warehouse|OtherBorrowings|RepurchaseAgreements|FederalHomeLoan"
)
SMALL = 0.01  # of all debt: lines below this change D/E less than gross or net book value does


@dataclass(frozen=True)
class Report:
    accession: str
    url: str
    now: datetime


def warning(code: str, **args: float | str) -> Json:
    return {"code": code, "args": args}


def far(value: float, other: float) -> bool:
    return abs(value / other - 1) > FAR


def weighted(
    numbers: dict[str, float | None], rates: dict[str, float], small: Iterable[str] = ()
) -> float | None:
    """The sum in units of one class, or nothing when a class that counts has no number.

    The order of the classes must not change the last digit, or every run would write the row again.
    """
    parts = []
    for key, rate in rates.items():
        number = numbers.get(key)
        if rate and number is None and key not in small:
            return None
        parts.append(rate * (number or 0))
    return math.fsum(parts) or None


def on_balance(one: Json) -> float | None:
    """The shares outstanding of the balance sheet, by the name that is nearest to the average.

    Some companies use the name of outstanding shares for the issued ones, or the other way round.
    """
    issued, treasury = one.get("issued"), one.get("treasury")
    average = one.get("basic")
    numbers = [one.get("balance"), issued - treasury if issued and treasury else None]
    numbers += [issued] if average else []
    found = [float(number) for number in numbers if number and number > 0]
    return (
        min(found, key=lambda v: abs(v - average)) if found and average else next(iter(found), None)
    )


def shares(found: Json, symbol: str, known: list[Row]) -> Json:
    """The shares of the company in units of the class of the symbol, and those of the symbol."""
    one, classes = found["shares"], found.get("classes") or {"counts": {}, "basic": {}}
    counts = classes["counts"]
    if one["state"] == "ok":
        listed = [classes["basic"].get(row["class"]) for row in known if len(known) == 1]
        return {
            "company": one["value"],
            "symbol": one["value"],
            "as_of": one["as_of"],
            "average": (average := one["basic"] or (listed and listed[0]) or None),
            "compare": average or one["balance"],
            "balance": on_balance(one),
        }
    if not counts:
        return {"reason": "NO_SHARE_COUNT"}
    if len(counts) == 1 and not known:
        number = next(iter(counts.values()))
        return {
            "company": number,
            "symbol": number,
            "as_of": classes["as_of"],
            "average": one["basic"],
            "compare": one["basic"] or one["balance"],
            "balance": on_balance(one) or next(iter(classes["balance"].values()), None),
        }
    if not known:
        return {"reason": "CLASS_RIGHTS_UNKNOWN"}
    if {row["class"] for row in known} != set(counts):
        return {"reason": "CLASSES_CHANGED"}
    rates = {
        row["class"]: float(row["rate"] or classes["rates"].get(row["class"], 0)) for row in known
    }
    if any(not rates[row["class"]] and row["rule"] == "rate_in_xbrl" for row in known):
        return {"reason": "NO_CONVERSION_RATE"}
    own = next((row["class"] for row in known if row["listed_as"] == symbol), None)
    whole = [r["class"] for r in known if r["average_covers"] == "company"]
    total = weighted(counts, rates) or 0
    small = [key for key, count in counts.items() if count * rates[key] < total / 1000]
    average = classes["basic"].get(whole[0]) if whole else weighted(classes["basic"], rates, small)
    mine = {row["class"] for row in known if row["counts_in"] == own}
    return {
        "company": total,
        "as_of": classes["as_of"],
        "symbol": weighted(counts, {key: rates[key] for key in mine}),
        "average": one["basic"] or average,
        "compare": one["basic"] or average or one["balance"] or weighted(classes["balance"], rates),
        "balance": weighted(classes["balance"], rates) or on_balance(one),
    }


def adjusted(one: Approval) -> bool:
    """The approval changed the cover number or added a warning. Neither shows in a new report."""
    return bool(one.use_shares != one.cover_shares or one.unvested_shares)


def hold(
    result: Json,
    symbol: str,
    report: Report,
    decisions: Decisions,
    read: Callable[[float, date], Cover],
) -> Json:
    """The shares to use, if the owner or the cover of this report says so (spec 03, section 3.6).

    A count far from the average is held. So is every new report of a symbol whose last approval
    left shares out or had a warning, also when the count is near the average: LLY is only 5.5%
    above it with the shares of a trust. And so is a symbol whose approval the owner took back.

    A held count is approved here only if the cover says how many shares are not outstanding.
    Otherwise the number of the last approval is used until the owner decides, if it can still be
    right. `read` is only asked about a held count.
    """
    if "reason" in result:
        return result
    cover = result["symbol"]
    for one in decisions.valid:
        if (one.symbol, one.accession, one.cover_shares) == (symbol, report.accession, cover):
            return approved(result, one)
    ratio = result["company"] / result["compare"] if result["compare"] else None
    last, blocked = decisions.last(symbol), symbol in decisions.blocked
    distant = bool(ratio and far(result["company"], result["compare"]))
    if not (blocked or distant or (last and adjusted(last))):
        return {"reason": "NOTHING_TO_COMPARE"} if ratio is None else result
    day = date.fromisoformat(result["as_of"])
    # With several classes the number of the cover is not that of the company.
    seen = read(cover, day) if result["company"] == cover else Cover(CLASSES)
    average = result["average"]
    use = cover - seen.left_out if seen.left_out else None
    # What the owner knew and the cover does not say must not be lost in silence.
    plain = last is None or not (last.unvested_shares or last.other_day or last.ratios != "ok")
    if use and average and plain and not blocked and abs(use - average) <= CLOSE * average:
        new = Approval(
            symbol=symbol,
            accession=report.accession,
            cover_shares=cover,
            cover_as_of=day,
            use_shares=use,
            method=f"the cover says: {seen.words}",
            url=report.url,
            decided_by=SYSTEM,
            decided_at=report.now,
        )
        return {**approved(result, new), "new_approval": new}
    held = {"held": True, "last": last, "seen": seen, "blocked": blocked, "cover": cover}
    if last is None:
        reason = "APPROVAL_REVOKED" if blocked else "FAR_FROM_AVERAGE"
        return {**result, **held, "reason": reason}
    before = approved(result, last)  # with its warnings, they are still true
    if abs(cover - last.cover_shares) > MOVED * last.cover_shares:
        merged = before["after_merger"]
        return {**result, **held, "reason": "APPROVAL_EXPIRED", "after_merger": merged}
    waiting = warning(
        WAITING,
        shares=last.use_shares,
        as_of=str(last.cover_as_of),
        accession=last.accession,
    )
    return {**before, **held, "warnings": [waiting, *before["warnings"]]}


def approved(result: Json, one: Approval) -> Json:
    scale = one.use_shares / result["symbol"]
    warnings = []
    if one.decided_by == SYSTEM:
        part = one.cover_shares - one.use_shares
        warnings.append(warning("SHARES_AUTO_APPROVED", shares_left_out=part, url=one.url))
    if one.unvested_shares:
        part = one.unvested_shares
        warnings.append(warning("UNVESTED_SHARES", shares=part, share=part / one.use_shares))
    if one.other_day:  # an exception: by the rule both counts are of the same day
        part, day = one.cover_shares - one.use_shares, str(one.other_day)
        warnings.append(warning("SHARES_LEFT_OUT_OF_OTHER_DAY", shares=part, day=day))
    return {
        **result,
        "company": result["company"] * scale,
        "symbol": one.use_shares,
        "approved": one.method,
        "after_merger": one.ratios == "after_merger",
        "warnings": warnings,
    }


def eps(found: Json, symbol: str, known: list[Row]) -> Json:
    if found["eps"]["state"] == "ok":
        if changes := found["eps"].get("changes"):  # maybe the history of another company
            return {"reason": "EPS_CHANGED", "changes": changes}
        return {"value": found["eps"]["value"]}
    by_class = found.get("eps_classes") or {}
    own = [row["class"] for row in known if row["listed_as"] == symbol]
    own = own or [found["classes"]["symbols"].get(plain(symbol))] if by_class else own
    if own and own[0] in by_class:
        return {"value": by_class[own[0]]}
    return {"reason": "NO_EPS_OF_CLASS" if by_class else "NO_EPS"}


def near(value: float, other: float) -> bool:
    return abs(value - other) <= 0.01 * abs(other)


def debt(found: Json) -> Json:
    """All debt of the balance sheet, or a reason. A line that may be left out makes it empty.

    Long-term debt + what is due in a year + short-term borrowing. Many companies use a name for
    another number than its definition says, so the lines must agree with each other.
    """
    data = found["debt"]
    if data["path"] not in DEBT_WHOLE:
        return {"reason": data["path"]}
    lines = {name: value for name, value in data["lines"].items() if value}
    line = lines.get
    current = line("LongTermDebtCurrent") or line("LongTermDebtAndCapitalLeaseObligationsCurrent")
    later = line("LongTermDebtNoncurrent") or line("LongTermDebtAndCapitalLeaseObligations")
    due, total = line("DebtCurrent"), data["value"]
    everything = data["path"] == DEBT_WHOLE[0]
    gross = (line("DebtInstrumentCarryingAmount") or 0) - (
        data["unamortized"] if data["unamortized"] and data["unamortized"] > 0 else 0
    )
    short_lines = {name: lines[name] for name in SHORT if name in lines}
    short = short_line(short_lines)
    if short is None:
        return {"reason": "SHORT_TERM_MAY_OVERLAP"}
    beside = short - sum({v for v in short_lines.values() if v != short})  # not named yet
    if short and current and abs(short / current - 1) < 0.003:
        short = 0.0  # one line of the balance sheet with two names
    if any(value > 1.02 * total for name in DEBT_LONG_TERM if (value := line(name))):
        return {"reason": "FORMULAS_DISAGREE"}
    if due and later:
        part = current or max(total - later, 0) if not everything else current or 0
        if short and not near(due, short) and due < 0.99 * (short + part):
            return {"reason": "SHORT_TERM_MAY_OVERLAP"}  # by its definition DebtCurrent has both
        if not 0.95 * total <= later + due <= 1.05 * total + (0 if everything else short + due):
            return {"reason": "FORMULAS_DISAGREE"}
        total, sure = later + due, True
    elif everything:
        sure = True
        long_term = [line(name) or 0 for name in DEBT_LONG_TERM]
        long_term += [later + (current or 0)] if later else []
        costs = data["unamortized"] or 0
        if short and any(near(value + short, total) for value in long_term if value):
            pass
        elif short and later and current and near(total, later + current + costs):
            total = later + current + short  # named all debt, but it is the long-term debt
        elif short and later and current and near(total, later + current):
            total += short
        elif short:
            return {"reason": "SHORT_TERM_MAY_OVERLAP"}
    elif later and current and abs(later + current - total) > 0.05 * total:
        return {"reason": "FORMULAS_DISAGREE"}
    elif due and current and due >= 0.99 * current:
        total, sure = total + max(due - current, short), True
    elif due:  # the name of long-term debt is also used for the part after one year
        if near(gross, total + due):
            total, sure = total + due, True
        elif near(gross, total):
            sure = False
        else:
            return {"reason": "CURRENT_PART_UNCLEAR"}
    else:
        total, sure = total + short, bool(short) or data["short"] == 0
    split = bool(later and (current or due))
    unclear = left_out(lines, [data["value"], current, later, due, short, beside, total], total)
    if gross > 1.05 * total and not split:
        unclear["DebtInstrumentCarryingAmount"] = gross
    if short or (due and later):  # drawn credit lines are in the short-term line
        unclear.pop("LineOfCredit", None)
    if sum(unclear.values()) > SMALL * total:
        return {"reason": "LINE_MAY_BE_LEFT_OUT", "lines": unclear}
    return {"value": total, "warnings": [] if sure else [warning("SHORT_TERM_DEBT_UNKNOWN")]}


def short_line(lines: dict[str, float]) -> float | None:
    """One number for the short-term borrowing, or nothing when the lines could overlap."""
    if not lines:
        return 0.0
    if whole := lines.get("ShortTermBorrowings"):
        parts = sum({value for value in lines.values() if value != whole})
        return whole if parts <= 1.01 * whole else None
    return sum(set(lines.values()))  # one number with two names counts once


def left_out(
    lines: dict[str, float], counted: list[float | None], total: float
) -> dict[str, float]:
    """Debt lines that are not a known part of the total."""
    known = {*SHORT, *DEBT_ALL, *DEBT_LONG_TERM, *DEBT_NONCURRENT, *DEBT_CURRENT}
    known.add("DebtInstrumentCarryingAmount")
    rest = {name: value for name, value in lines.items() if name not in known}
    unclear = {name: value for name, value in rest.items() if value > 1.02 * total}
    for name, value in rest.items():
        if not DOUBTFUL.search(name) or name.startswith("LongTermDebt"):
            continue
        others = [v for other, v in rest.items() if other != name][:12]
        sums = (value + sum(group) for size in range(4) for group in combinations(others, size))
        if not any(near(number, part) for number in sums for part in counted if part):
            unclear[name] = value
    return unclear


def parent_equity(found: Json) -> Json:
    """The equity of the shareholders of the company, with preferred stock.

    Some companies report only a total that has the part of other owners of their subsidiaries. That
    part is taken off when the report has it for the same day and as a part of this total.
    """
    equity = found["equity"]
    if equity["state"] != "ok":
        return {"reason": "NO_EQUITY"}
    total = equity["value"]
    if equity["name"] == EQUITY[0]:
        return {"value": total, "warnings": []}

    def same(one: float, other: float) -> bool:
        return abs(one - other) <= ROUNDING

    lines = equity["lines"]
    parent, other = lines["parent"], lines["other_minority"]
    named = [value for value in (*lines["parts"], lines["minority"]) if value is not None]
    # Some reports use these names for the part that can be redeemed, which is not in equity.
    parts = [value for value in named if not (value and value in lines["redeemable"])]
    if not parts and other is not None and any(same(total - other, value) for value in parent):
        parts.append(other)
    if any(not same(parts[0], part) for part in parts):
        return {"reason": "NONCONTROLLING_UNCLEAR", "lines": parts, "total": total}
    value = total - (parts[0] if parts else 0)
    if any(not same(value, line) for line in parent):
        return {"reason": "PARENT_EQUITY_DISAGREES", "lines": [*parent, value], "total": total}
    if not parts:
        return {"value": value, "warnings": [warning("NONCONTROLLING_MAY_BE_INCLUDED")]}
    return {"value": value, "warnings": [], "total": total, "left_out": parts[0]}


def parent_income(data: Json) -> Json:
    """The income of 12 months without the part of other owners of the subsidiaries."""
    income, everybody, others = data["income"], data["all_income"], data["minority_income"]
    if income is not None:
        if others and income == everybody:  # the name of the parent has the total
            return {"reason": "INCOME_NOT_OF_PARENT"}
        return {"value": income}
    if everybody is None:
        return {"reason": "NO_INCOME"}
    if others is not None:
        return {"value": everybody - others}
    return {"reason": "INCOME_NOT_OF_PARENT"} if data["minority"] else {"value": everybody}


def common(found: Json, equity: Json) -> Json:
    """Equity and income of the common shareholders, for P/B and ROE."""
    data = found["common"]
    preferred, count = data["preferred"], data["preferred_shares"]
    signs = bool(preferred or count or (data["dividends"] and count != 0))
    result: Json = {}
    if "reason" in equity:
        result["equity"] = {"reason": equity["reason"]}
    # A value of less than a dollar per share is the par value, the rest is in other lines.
    elif signs and (not preferred or (count and preferred < count)):
        more = [warning("PREFERRED_MAY_BE_INCLUDED")]
        result["equity"] = {"value": equity["value"], "warnings": equity["warnings"] + more}
    else:
        value = equity["value"] - (preferred or 0)
        result["equity"] = {"value": value, "warnings": equity["warnings"]}
    income = parent_income(data)
    if data["common_income"] is not None:
        result["income"] = {"value": data["common_income"]}
    elif "reason" in income or not signs:
        result["income"] = income
    elif data["dividends"] is not None:
        result["income"] = {"value": income["value"] - data["dividends"]}
    else:
        result["income"] = {"reason": "NO_COMMON_INCOME"}
    return result

"""The rules that the owner chose in decision 0006.

A value that breaks a rule is empty and has a reason, which is a code. No value is replaced by an
estimate, an older one or 0.
"""

import re
from collections.abc import Iterable
from itertools import combinations

from pipelines.providers.sec_edgar._facts import (
    DEBT_ALL,
    DEBT_CURRENT,
    DEBT_LONG_TERM,
    DEBT_NONCURRENT,
    DEBT_SHORT,
    DEBT_WHOLE,
    Json,
)
from pipelines.providers.sec_edgar._reports import plain

type Row = dict[str, str]  # of a file in data/reference

FAR = 0.10  # from the average of the quarter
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


def far(value: float, other: float) -> bool:
    return abs(value / other - 1) > FAR


def weighted(
    numbers: dict[str, float | None], rates: dict[str, float], small: Iterable[str] = ()
) -> float | None:
    """The sum in units of one class, or nothing when a class that counts has no number."""
    total = 0.0
    for key, rate in rates.items():
        number = numbers.get(key)
        if rate and number is None and key not in small:
            return None
        total += rate * (number or 0)
    return total or None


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
            "compare": one["basic"] or (listed and listed[0]) or one["balance"],
            "balance": on_balance(one),
        }
    if not counts:
        return {"reason": "NO_SHARE_COUNT"}
    if len(counts) == 1 and not known:
        number = next(iter(counts.values()))
        return {
            "company": number,
            "symbol": number,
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
        "symbol": weighted(counts, {key: rates[key] for key in mine}),
        "compare": one["basic"] or average or one["balance"] or weighted(classes["balance"], rates),
        "balance": weighted(classes["balance"], rates) or on_balance(one),
    }


def hold(result: Json, symbol: str, accession: str, approvals: list[Row]) -> Json:
    """Holds a count far from the average, unless the owner approved it for this very report."""
    if "reason" in result:
        return result
    for row in approvals:
        if (row["symbol"], row["accession"]) == (symbol, accession):
            if float(row["cover_shares"]) != result["symbol"]:
                break
            scale = float(row["use_shares"]) / result["symbol"]
            approved = {
                **result,
                "company": result["company"] * scale,
                "symbol": float(row["use_shares"]),
                "approved": row["reason"],
            }
            if row["unvested_shares"]:
                part = float(row["unvested_shares"])
                approved["warning"] = (
                    f"includes about {part / 1e6:.1f} million shares that are not vested "
                    f"({part / approved['symbol']:.1%})"
                )
            if row["other_day"]:  # an exception: by the rule both counts are of the same day
                part = float(row["cover_shares"]) - float(row["use_shares"])
                approved["warning"] = (
                    f"leaves out {part / 1e6:.1f} million shares, a count of {row['other_day']}"
                )
            if row["ratios"] == "after_merger":
                approved["no_ratios"] = "shares of after a merger, report of before it"
            return approved
    if not result["compare"]:
        return {"reason": "NOTHING_TO_COMPARE"}
    if far(result["company"], result["compare"]):
        ratio = result["company"] / result["compare"]
        return {"reason": "FAR_FROM_AVERAGE", "ratio": ratio, **result, "held": True}
    return result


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
    return {"value": total} if sure else {"value": total, "warning": "SHORT_TERM_DEBT_UNKNOWN"}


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


def common(found: Json) -> Json:
    """Equity and income of the common shareholders, for P/B and ROE."""
    data, equity = found["common"], found["equity"]
    preferred, count = data["preferred"], data["preferred_shares"]
    signs = bool(preferred or count or (data["dividends"] and count != 0))
    result: Json = {}
    if equity["state"] != "ok":
        result["equity"] = {"reason": "NO_EQUITY"}
    # A value of less than a dollar per share is the par value, the rest is in other lines.
    elif signs and (not preferred or (count and preferred < count)):
        result["equity"] = {"value": equity["value"], "warning": "PREFERRED_MAY_BE_INCLUDED"}
    else:
        result["equity"] = {"value": equity["value"] - (preferred or 0)}
    if data["common_income"] is not None:
        result["income"] = {"value": data["common_income"]}
    elif data["income"] is None and not signs and data["all_income"] is not None:
        result["income"] = {"value": data["all_income"]}
    elif data["income"] is None:
        result["income"] = {"reason": "NO_INCOME"}
    elif not signs:
        result["income"] = {"value": data["income"]}
    elif data["dividends"] is not None:
        result["income"] = {"value": data["income"] - data["dividends"]}
    else:
        result["income"] = {"reason": "NO_COMMON_INCOME"}
    return result

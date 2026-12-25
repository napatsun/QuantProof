"""Spike: the rules of docs/decisions/0006 on the SEC files that open_data_check.py has read.

uv run python scripts/spikes/sec_rules.py            # from the cache, no network
uv run python scripts/spikes/sec_rules.py --sample   # reads the reports of the sample from sec.gov

A value that breaks a rule is empty and has a reason. No value is replaced by an estimate.
"""

import argparse
import csv
import json
import random
import re
import sys
from collections.abc import Iterable
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from itertools import combinations
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dotenv import dotenv_values
from spikes import open_data_check as sec

type Json = dict[str, Any]

CLASSES = sec.ROOT / "data/reference/sec_share_classes.csv"
APPROVALS = sec.ROOT / "data/reference/sec_share_approvals.csv"
FAR = 0.10  # from the average of the quarter
NO_SHORT_TERM = "may not include short-term debt"
WITH_PREFERRED = "may include preferred stock"
SHORT = (
    *sec.DEBT_SHORT,
    "ShortTermBankLoansAndNotesPayable",
    "ShortTermNonBankLoansAndNotesPayable",
)
# Lines that some companies show beside the long-term debt, not in it.
DOUBTFUL = re.compile(
    r"Current$|LineOfCredit|SecuredDebt$|SecuredBorrowings|LoansPayable|NotesPayable$"
    r"|Warehouse|OtherBorrowings|RepurchaseAgreements|FederalHomeLoan"
)
OVERLAP = "the lines of short-term debt overlap or not, not clear"
DISAGREE = "two formulas disagree"
SMALL = 0.01  # of all debt: lines below this change D/E less than gross or net book value does
FIRST = [
    "C",
    "KEY",
    "USB",
    "DTE",
    "ETR",
    "EVRG",
    "EQIX",
    "ESS",
    "REG",
    "BF.B",
    "HSY",
    "META",
    "NKE",
    "TSN",
    "APH",
    "BKNG",
    "HON",
    "ECHO",
    "EIX",
    "HIG",
    "LDOS",
    "MPC",
    "VRSK",
    "WMB",
]
NAMED = [
    "AAPL",
    "MSFT",
    "NVDA",
    "AMZN",
    "GOOGL",
    "GOOG",
    "META",
    "BRK.B",
    "JPM",
    "V",
]  # compared by share count
SUSPECTS = ["RKT", "VYLR", "TDG", "BALL", "PYPL"]  # their debt had a line that was not counted
SEED = 20261226
# Groups that a wrong rule would hurt most. The rest of the sample is from all other members.
GROUPS = {
    "bank": (3, "BAC C CFG FITB HBAN JPM KEY MTB PNC RF TFC USB WFC"),
    "utility": (3, "AEE AEP CEG CMS D DTE DUK ES ETR EVRG EXC FE LNT NEE PEG PPL SO SRE WEC XEL"),
    "REIT": (3, "AMT AVB EQIX EQR ESS KIM O PLD PSA REG SPG VICI VTR WELL"),
    "classes": (5, ""),  # all companies of the reference file
    "split": (2, "APH BKNG CRWD DD HON KLAC MNST NFLX NOW TPL"),
}
OTHERS = 10


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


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


def shares(found: Json, symbol: str, known: list[dict[str, str]]) -> Json:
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
        return {"reason": "no share count of the newest report"}
    if len(counts) == 1 and not known:
        number = next(iter(counts.values()))
        return {
            "company": number,
            "symbol": number,
            "compare": one["basic"] or one["balance"],
            "balance": on_balance(one) or next(iter(classes["balance"].values()), None),
        }
    if not known:
        return {"reason": "several classes, no written rate or equal rights"}
    if {row["class"] for row in known} != set(counts):
        return {"reason": "the classes changed since they were checked"}
    rates = {
        row["class"]: float(row["rate"] or classes["rates"].get(row["class"], 0)) for row in known
    }
    if any(not rates[row["class"]] and row["rule"] == "rate_in_xbrl" for row in known):
        return {"reason": "no conversion rate in the newest report"}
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


def hold(result: Json, symbol: str, accession: str, approvals: list[dict[str, str]]) -> Json:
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
        return {"reason": "nothing to compare the share count with"}
    if far(result["company"], result["compare"]):
        ratio = result["company"] / result["compare"]
        return {"reason": "more than 10% from the average", "ratio": ratio, **result, "held": True}
    return result


def eps(found: Json, symbol: str, known: list[dict[str, str]]) -> Json:
    if found["eps"]["state"] == "ok":
        if changes := found["eps"].get("changes"):  # maybe the history of another company
            return {"reason": "EPS of the same months changed by more than 10%", "changes": changes}
        return {"value": found["eps"]["value"]}
    by_class = found.get("eps_classes") or {}
    own = [row["class"] for row in known if row["listed_as"] == symbol]
    own = own or [found["classes"]["symbols"].get(sec.plain(symbol))] if by_class else own
    if own and own[0] in by_class:
        return {"value": by_class[own[0]]}
    return {"reason": "no EPS of the listed class" if by_class else "no EPS of 12 months"}


def near(value: float, other: float) -> bool:
    return abs(value - other) <= 0.01 * abs(other)


def debt(found: Json) -> Json:
    """All debt of the balance sheet, or a reason. A line that may be left out makes it empty.

    Long-term debt + what is due in a year + short-term borrowing. Many companies use a name for
    another number than its definition says, so the lines must agree with each other.
    """
    data = found["debt"]
    if data["path"] not in sec.DEBT_WHOLE:
        return {"reason": data["path"]}
    lines = {name: value for name, value in data["lines"].items() if value}
    line = lines.get
    current = line("LongTermDebtCurrent") or line("LongTermDebtAndCapitalLeaseObligationsCurrent")
    later = line("LongTermDebtNoncurrent") or line("LongTermDebtAndCapitalLeaseObligations")
    due, total = line("DebtCurrent"), data["value"]
    everything = data["path"] == sec.DEBT_WHOLE[0]
    gross = (line("DebtInstrumentCarryingAmount") or 0) - (
        data["unamortized"] if data["unamortized"] and data["unamortized"] > 0 else 0
    )
    short_lines = {name: lines[name] for name in SHORT if name in lines}
    short = short_line(short_lines)
    if short is None:
        return {"reason": OVERLAP}
    beside = short - sum({v for v in short_lines.values() if v != short})  # not named yet
    if short and current and abs(short / current - 1) < 0.003:
        short = 0.0  # one line of the balance sheet with two names
    if any(value > 1.02 * total for name in sec.DEBT_LONG_TERM if (value := line(name))):
        return {"reason": DISAGREE}
    if due and later:
        part = current or max(total - later, 0) if not everything else current or 0
        if short and not near(due, short) and due < 0.99 * (short + part):
            return {"reason": OVERLAP}  # by its definition DebtCurrent has both
        if not 0.95 * total <= later + due <= 1.05 * total + (0 if everything else short + due):
            return {"reason": DISAGREE}
        total, sure = later + due, True
    elif everything:
        sure = True
        long_term = [line(name) or 0 for name in sec.DEBT_LONG_TERM]
        long_term += [later + (current or 0)] if later else []
        costs = data["unamortized"] or 0
        if short and any(near(value + short, total) for value in long_term if value):
            pass
        elif short and later and current and near(total, later + current + costs):
            total = later + current + short  # named all debt, but it is the long-term debt
        elif short and later and current and near(total, later + current):
            total += short
        elif short:
            return {"reason": OVERLAP}
    elif later and current and abs(later + current - total) > 0.05 * total:
        return {"reason": DISAGREE}
    elif due and current and due >= 0.99 * current:
        total, sure = total + max(due - current, short), True
    elif due:  # the name of long-term debt is also used for the part after one year
        if near(gross, total + due):
            total, sure = total + due, True
        elif near(gross, total):
            sure = False
        else:
            return {"reason": "long-term debt with or without what is due in a year, not clear"}
    else:
        total, sure = total + short, bool(short) or data["short"] == 0
    split = bool(later and (current or due))
    unclear = left_out(lines, [data["value"], current, later, due, short, beside, total], total)
    if gross > 1.05 * total and not split:
        unclear["DebtInstrumentCarryingAmount"] = gross
    if short or (due and later):  # drawn credit lines are in the short-term line
        unclear.pop("LineOfCredit", None)
    if sum(unclear.values()) > SMALL * total:
        return {"reason": "a debt line that may be left out", "lines": unclear}
    return {"value": total} if sure else {"value": total, "warning": NO_SHORT_TERM}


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
    known = {*SHORT, *sec.DEBT_ALL, *sec.DEBT_LONG_TERM, *sec.DEBT_NONCURRENT, *sec.DEBT_CURRENT}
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
        result["equity"] = {"reason": "no equity of the newest report"}
    # A value of less than a dollar per share is the par value, the rest is in other lines.
    elif signs and (not preferred or (count and preferred < count)):
        result["equity"] = {"value": equity["value"], "warning": WITH_PREFERRED}
    else:
        result["equity"] = {"value": equity["value"] - (preferred or 0)}
    if data["common_income"] is not None:
        result["income"] = {"value": data["common_income"]}
    elif data["income"] is None and not signs and data["all_income"] is not None:
        result["income"] = {"value": data["all_income"]}
    elif data["income"] is None:
        result["income"] = {"reason": "no income of 12 months"}
    elif not signs:
        result["income"] = {"value": data["income"]}
    elif data["dividends"] is not None:
        result["income"] = {"value": data["income"] - data["dividends"]}
    else:
        result["income"] = {"reason": "no income of the common shareholders"}
    return result


def found_balance(found: Json, symbol: str, known: list[dict[str, str]]) -> float | None:
    """Cover / balance sheet, before any approval. It finds treasury shares below the 10%."""
    count = shares(found, symbol, known)
    if not count.get("balance"):
        return None
    return float(count["company"] / count["balance"])


def values(files: sec.Files, symbol: str, cik: int) -> Json:
    api = json.loads(files.get("facts", "", f"facts-{cik}.json", json.loads))
    filings = files.filings(cik)
    old = sec.PREDECESSORS.get(symbol)
    since = sec.since_report(filings or (files.filings(old) if old else []))
    assert since is not None  # noqa: S101
    found = sec.measure(api, since)
    gap = old or any(found[kind]["state"] != "ok" for kind in ("shares", "eps", "equity"))
    if gap or found["debt"]["path"] not in sec.DEBT_WHOLE:
        found = sec.with_files(files, api, cik, old, True, since)
    known = [row for row in read_csv(CLASSES) if int(row["cik"]) == cik]
    accession = filings[0]["accn"] if filings else ""
    equity = found["equity"]
    return {
        "report": [f"{f['form']} {f['end']}" for f in filings[:1]],
        "accession": accession,
        "shares": hold(shares(found, symbol, known), symbol, accession, read_csv(APPROVALS)),
        "eps": eps(found, symbol, known),
        "equity": {"value": equity["value"]}
        if equity["state"] == "ok"
        else {"reason": "no equity of the newest report"},
        "debt": debt(found),
        "common": common(found),
        "balance": found_balance(found, symbol, known),
    }


def read_values(member: tuple[str, int]) -> Json:
    return values(sec.Files(offline, sec.SEC_CACHE), *member)


def offline(url: str) -> bytes:
    raise sec.FetchError("not in the cache")


def ciks() -> dict[str, int]:
    body = sec.cached(offline, sec.SEC_TICKERS, sec.SEC_CACHE / "tickers.json.gz", json.loads)
    listed = {row["ticker"]: row["cik_str"] for row in json.loads(body).values()}
    members = [row["symbol"] for row in read_csv(sec.REFERENCE) if not row["valid_to"]]
    return {s: listed[s.replace(".", "-")] for s in members}


def sample(good: list[str], members: dict[str, int]) -> dict[str, list[str]]:
    """The same symbols in every run: members with all four values that nobody has compared."""
    pick = random.Random(SEED)  # noqa: S311
    free = sorted(set(good) - {*FIRST, *NAMED, *SUSPECTS})
    classes = {int(row["cik"]) for row in read_csv(CLASSES)}
    groups = {name: (count, symbols.split()) for name, (count, symbols) in GROUPS.items()}
    groups["classes"] = GROUPS["classes"][0], [s for s in members if members[s] in classes]
    chosen: dict[str, list[str]] = {}
    for group, (count, symbols) in groups.items():
        taken = {s for part in chosen.values() for s in part}
        chosen[group] = sorted(
            pick.sample([s for s in sorted(symbols) if s in free and s not in taken], count)
        )
    named = {s for _, symbols in groups.values() for s in symbols}
    chosen["other"] = sorted(pick.sample([s for s in free if s not in named], OTHERS))
    return chosen


def summary(found: dict[str, Json]) -> Json:
    def reasons(kind: str) -> dict[str, str]:
        groups: dict[str, list[str]] = {}
        for symbol, value in found.items():
            if "reason" in value[kind]:
                groups.setdefault(value[kind]["reason"], []).append(symbol)
        return {reason: sec.listing(symbols) for reason, symbols in groups.items()}

    off = {s: v["balance"] for s, v in found.items() if v["balance"]}
    return {
        "complete": {
            kind: sec.percent(sum("reason" not in v[kind] for v in found.values()), len(found))
            for kind in sec.VALUES
        },
        "empty": {kind: reasons(kind) for kind in sec.VALUES},
        "held": {
            s: {
                "report": v["report"],
                "accession": v["accession"],
                "cover": v["shares"]["company"],
                "average": v["shares"]["compare"],
                "ratio": round(v["shares"]["ratio"], 3),
            }
            for s, v in found.items()
            if v["shares"].get("held")
        },
        "cover / balance sheet": {
            "compared": sec.percent(len(off), len(found)),
            "2-10% apart": {s: round(x, 3) for s, x in off.items() if 0.02 < abs(x - 1) <= FAR},
            "more": {s: round(x, 3) for s, x in off.items() if abs(x - 1) > FAR},
            "no balance sheet number, 2-10% above the average": {
                s: round(v["shares"]["company"] / v["shares"]["compare"], 3)
                for s, v in found.items()
                if not v["balance"]
                and v["shares"].get("compare")
                and 0.02 < v["shares"]["company"] / v["shares"]["compare"] - 1 <= FAR
            },
        },
        NO_SHORT_TERM: sum("warning" in v["debt"] for v in found.values()),
    }


def read_sample(files: sec.Files, symbols: dict[str, bool], numbers: dict[str, int]) -> Json:
    """The newest report as the company wrote it, and the newest 10-K where the value is True."""

    def read(symbol: str) -> str:
        cik = numbers[symbol]
        try:
            for filing in files.needed(cik, symbols[symbol]):
                number = filing["accn"].replace("-", "")
                url = sec.SEC_REPORT.format(cik=cik, filing=number, name=filing["document"])
                files.get("reports", url, f"text-{cik}-{number}.htm", lambda _: None)
        except sec.FetchError as error:
            return str(error)
        return "read"

    with ThreadPoolExecutor(sec.SEC_THREADS) as pool:
        return dict(zip(symbols, pool.map(read, symbols), strict=True))


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--sample", action="store_true", help="read the reports of the sample")
    parser.add_argument("--env-file", type=Path, default=sec.ROOT / ".env")
    args = parser.parse_args()
    numbers = ciks()
    with ProcessPoolExecutor(4) as pool:
        found = dict(
            zip(numbers, pool.map(read_values, numbers.items(), chunksize=20), strict=True)
        )
    result = summary(found)
    good = [s for s, v in found.items() if all("reason" not in v[kind] for kind in sec.VALUES)]
    result["sample"] = sample(good, numbers)
    if args.sample:
        email = (dotenv_values(args.env_file).get("SEC_CONTACT_EMAIL") or "").strip()
        print(f"SEC_CONTACT_EMAIL: {'set' if email else 'empty'}")
        if not email:
            return 1
        apart = result["cover / balance sheet"]
        wanted = [*NAMED, *SUSPECTS, *result["held"]]
        wanted += [s for name, part in apart.items() if name != "compared" for s in part]
        symbols = dict.fromkeys(wanted, False)
        symbols |= {s: True for group in result["sample"].values() for s in group}
        try:
            files = sec.Files(sec.make_sec_fetch(f"personal-research {email}"), sec.SEC_CACHE)
            result["read"] = sec.tally(read_sample(files, symbols, numbers).values())
        except Exception as error:  # a traceback could contain the email
            sys.exit(f"stopped: {type(error).__name__} while reading the sample")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())

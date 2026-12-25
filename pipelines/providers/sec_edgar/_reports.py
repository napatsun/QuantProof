"""The XBRL file of one report.

It has what `companyfacts` leaves out: numbers per share class, and reports that the API does not
have. A joint report has numbers of several registrants: only those of the company itself count,
never those of a subsidiary.
"""

import re
from datetime import date
from xml.etree import ElementTree

from pipelines.providers.sec_edgar._facts import (
    BALANCE_SHARES,
    BASIC_SHARES,
    CLASS_RATE,
    COMMON_INCOME,
    COVER_SHARES,
    DEBT_KNOWN,
    DEBT_LIKE,
    EPS_BASIC,
    EPS_DILUTED,
    EPS_UNIT,
    EQUITY,
    ISSUED_SHARES,
    JOIN_USD,
    MINORITY,
    MINORITY_INCOME,
    NOT_DEBT,
    OTHER_MINORITY,
    PREFERRED,
    PREFERRED_DIVIDENDS,
    PREFERRED_SHARES,
    REDEEMABLE,
    TREASURY_SHARES,
    UNAMORTIZED,
    WEIGHTED_SHARES,
    Json,
    eps_periods,
    fresh_value,
    newest,
    rows,
    state,
)

CLASS_AXIS, ENTITY_AXIS = "StatementClassOfStockAxis", "LegalEntityAxis"
EQUITY_AXIS = "StatementEquityComponentsAxis"
EQUITY_PARTS = {"ParentMember": "parent", "NoncontrollingInterestMember": "minority"}
FILE_NAMES = {
    *PREFERRED,
    *UNAMORTIZED,
    MINORITY,
    MINORITY_INCOME,
    OTHER_MINORITY,
    *REDEEMABLE,
    "ProfitLoss",
    *PREFERRED_SHARES,
    *PREFERRED_DIVIDENDS,
    *COMMON_INCOME,
    ISSUED_SHARES,
    *TREASURY_SHARES,
    *DEBT_KNOWN,
    *JOIN_USD,
    *EQUITY,
    *EPS_DILUTED,
    *EPS_BASIC,
    *WEIGHTED_SHARES,
    *BALANCE_SHARES,
    COVER_SHARES,
    CLASS_RATE,
    "TradingSymbol",
}
NOT_COMMON = re.compile(r"Preferred|Units?$|Diluted|Warrant")


class OtherCompanyError(Exception):
    """The report has no numbers of the company that was asked for."""


def local(name: str) -> str:
    """The name without its namespace: {uri}Name or prefix:Name."""
    return re.split(r"[}:]", name)[-1]


def class_key(member: str) -> str:
    """BRK has CommonClassBMember for shares and EquivalentClassBMember for EPS: both are B."""
    found = re.search(r"Class([A-Z]\d?)(?:[A-Z][a-z].*)?Member$", member)
    return found[1] if found else member.removesuffix("Member")


def read_report(xml: bytes, cik: int, form: str, filed: str) -> Json:
    """The facts of one report: of the whole company as in companyfacts, and per share class."""
    root = ElementTree.fromstring(xml)  # noqa: S314
    contexts: dict[str, tuple[Json, dict[str, str]]] = {}
    for context in root.iter("{http://www.xbrl.org/2003/instance}context"):
        day = {local(e.tag): (e.text or "").strip() for e in context.findall(".//{*}period/*")}
        dates = {"end": day.get("instant") or day.get("endDate", "")}
        if "startDate" in day:
            dates["start"] = day["startDate"]
        members = {
            local(e.attrib["dimension"]): local((e.text or "").strip())
            for e in context.findall(".//{*}explicitMember")
        }
        members |= {local(e.attrib["dimension"]): "typed" for e in context.iter("{*}typedMember")}
        contexts[context.attrib["id"]] = dates, members
    own = {
        contexts[e.attrib["contextRef"]][1].get(ENTITY_AXIS)
        for e in root.iterfind("{*}EntityCentralIndexKey")
        if (e.text or "").strip().isdigit() and int(e.text or 0) == cik
    }
    if not own:
        raise OtherCompanyError
    company: Json = {"facts": {"us-gaap": {}, "dei": {}}}
    classes: Json = {}
    symbols: dict[str, str] = {}
    parts: list[Json] = []
    for e in root:
        name = local(e.tag)
        if name not in FILE_NAMES and (NOT_DEBT.search(name) or not DEBT_LIKE.search(name)):
            continue
        if e.attrib.get("contextRef") not in contexts:
            continue
        dates, members = contexts[e.attrib["contextRef"]]
        if members.get(ENTITY_AXIS) not in own | {None}:
            continue
        rest = {axis: member for axis, member in members.items() if axis != ENTITY_AXIS}
        if set(rest) == {EQUITY_AXIS} and name in EQUITY and "start" not in dates:
            part, text = EQUITY_PARTS.get(rest[EQUITY_AXIS]), (e.text or "").strip()
            if part and text:
                parts.append({"part": part, "end": dates["end"], "val": float(text)})
        if set(rest) - {CLASS_AXIS}:
            continue
        key = class_key(rest[CLASS_AXIS]) if rest else ""
        text = (e.text or "").strip()
        if name == "TradingSymbol":
            symbols[plain(text)] = key
            continue
        try:
            fact = {**dates, "val": float(text), "form": form, "filed": filed, "accn": ""}
        except ValueError:  # an empty number
            continue
        per_share = "PerShare" in name or "PerDilutedShare" in name
        unit = EPS_UNIT if per_share else "shares" if "Shares" in name else "USD"
        if name == CLASS_RATE:
            unit = "pure"
        target = classes.setdefault(key, {"facts": {}}) if rest else company
        group = "dei" if name == COVER_SHARES else "us-gaap"
        names = target["facts"].setdefault(group, {})
        names.setdefault(name, {"units": {unit: []}})["units"][unit].append(fact)
    return {"company": company, "classes": classes, "symbols": symbols, "equity_parts": parts}


def merge(target: Json, more: Json) -> None:
    for group, names in more["facts"].items():
        for name, concept in names.items():
            units = target["facts"].setdefault(group, {}).setdefault(name, {"units": {}})["units"]
            for unit, found in concept["units"].items():
                units.setdefault(unit, []).extend(found)


def class_facts(reports: list[Json], since: date) -> Json:
    """Share counts, EPS and written conversion rates of the classes of common stock."""
    classes: Json = {}
    symbols: dict[str, str] = {}
    for report in reports:
        symbols |= report["symbols"]
        for key, found in report["classes"].items():
            merge(classes.setdefault(key, {"facts": {}}), found)
    counts, rates, ends = {}, {}, []
    basic = {k: fresh_value(f, BASIC_SHARES, "shares", since) for k, f in classes.items()}
    balance = {k: fresh_value(f, BALANCE_SHARES, "shares", since) for k, f in classes.items()}
    for key, found in classes.items():
        if NOT_COMMON.search(key):
            continue
        rate = newest(found, [CLASS_RATE], "pure", since)
        if rate and state(rate, since) == "ok" and rate[1]["val"] > 0:
            rates[key] = rate[1]["val"]
        cover = newest(found, [COVER_SHARES], "shares", since)
        if state(cover, since) == "ok" and cover and cover[1]["val"] > 0:
            counts[key] = cover[1]["val"]
            ends.append(cover[1]["end"])
    eps = {}
    for key, found in classes.items():
        for names in (EPS_DILUTED, EPS_BASIC):
            by_period = eps_periods(found, names)
            if by_period:
                eps[key] = by_period
                break
    return {
        "counts": counts,
        "as_of": min(ends, default=None),
        "eps": eps,
        "rates": rates,
        "symbols": symbols,
        "basic": basic,
        "balance": balance,
    }


def same_history(old: Json, new: Json) -> tuple[int, int]:
    """(equal, all) numbers of periods that both CIKs report. A safe join needs them all equal."""
    equal = total = 0
    for names, unit in ((JOIN_USD, "USD"), (EPS_DILUTED, EPS_UNIT)):
        for name in names:
            before = {(f.get("start"), f["end"]): f["val"] for f in rows(old, name, unit)}
            after = {(f.get("start"), f["end"]): f["val"] for f in rows(new, name, unit)}
            both = before.keys() & after.keys()
            total += len(both)
            equal += sum(before[key] == after[key] for key in both)
    return equal, total


def plain(symbol: str) -> str:
    return re.sub(r"[^A-Z0-9]", "", symbol.upper())

"""All values of one company: the API first, then the reports that it does not have."""

import copy
from datetime import date, datetime

from app.db.approvals import Decisions

from pipelines.providers.sec_edgar import _facts as facts
from pipelines.providers.sec_edgar import _reports as reports
from pipelines.providers.sec_edgar import _rules as rules
from pipelines.providers.sec_edgar._client import (
    FetchError,
    Files,
    NotFoundError,
    link,
    since_report,
)
from pipelines.providers.sec_edgar._cover import NOT_FETCHED, Cover, plain_text, read_cover
from pipelines.providers.sec_edgar._facts import Json
from pipelines.providers.sec_edgar._rules import Row

PREDECESSORS = {"SYY": 96021, "XOM": 34088}  # new holding companies, checked by hand on EDGAR


class NoReportError(Exception):
    """The company has never filed a 10-K or a 10-Q."""


def values(
    files: Files, symbol: str, cik: int, classes: list[Row], decisions: Decisions, now: datetime
) -> Json:
    """The values of one symbol after all rules. An empty value has a `reason`."""
    api, filings = files.facts(cik), files.filings(cik)
    old = PREDECESSORS.get(symbol)
    since = since_report(filings or (files.filings(old) if old else []))
    if since is None:
        raise NoReportError
    found = facts.measure(api, since)
    gap = old or any(found[kind]["state"] != "ok" for kind in ("shares", "eps", "equity"))
    if gap or found["debt"]["path"] not in facts.DEBT_WHOLE:
        found = with_reports(files, api, cik, old, since)
    if found["equity"]["name"] == facts.EQUITY[1]:
        found["equity"]["lines"] = equity_lines(files, api, filings[0], found["equity"]["end"])
    known = [row for row in classes if int(row["cik"]) == cik]
    accession, url = (filings[0]["accn"], link(filings[0])) if filings else ("", "")

    def read(count: float, day: date) -> Cover:
        try:
            return read_cover(plain_text(files.text(filings[0])), count, day)
        except FetchError:  # the owner can still decide, and the next run asks again
            return Cover(NOT_FETCHED)

    count, equity = rules.shares(found, symbol, known), rules.parent_equity(found)
    return {
        "filing": filings[0] if filings else None,
        "last_filing": (filings or files.filings(old or cik))[0],
        "treasury": found["shares"]["treasury"],
        "treasury_as_of": found["shares"]["treasury_as_of"],
        "one_class": count.get("company") == count.get("symbol"),
        "shares": rules.hold(count, symbol, rules.Report(accession, url, now), decisions, read),
        "eps": rules.eps(found, symbol, known),
        "equity": equity,
        "debt": rules.debt(found),
        "common": rules.common(found, equity),
        # Before any approval. It finds treasury shares below the 10%.
        "cover_to_balance": count["company"] / count["balance"] if count.get("balance") else None,
    }


def equity_lines(files: Files, api: Json, filing: Json, day: str) -> Json:
    """Every line about the owners of the equity of one day, from the API and the newest report."""
    sources, parts = [api], []
    try:
        report = reports.read_report(
            files.report(filing), filing["cik"], filing["form"], filing["filed"]
        )
        sources.append(report["company"])
        parts = [part for part in report["equity_parts"] if part["end"] == day]
    except NotFoundError, reports.OtherCompanyError:
        pass

    def line(name: str) -> float | None:
        values = [facts.same_day(source, name, "USD", day) for source in sources]
        return next((value for value in reversed(values) if value is not None), None)

    parent = line(facts.EQUITY[0])
    return {
        "parent": [part["val"] for part in parts if part["part"] == "parent"]
        + ([parent] if parent is not None else []),
        "parts": [part["val"] for part in parts if part["part"] == "minority"],
        "minority": line(facts.MINORITY),
        "other_minority": line(facts.OTHER_MINORITY),
        "redeemable": [value for name in facts.REDEEMABLE if (value := line(name))],
    }


def with_reports(files: Files, api: Json, cik: int, old_cik: int | None, since: date) -> Json:
    """The values from the API, the newest report and the newest 10-K together."""
    merged = copy.deepcopy(api)
    filings = needed(files, cik)
    if old_cik:
        old = files.facts(old_cik)
        equal, total = reports.same_history(old, merged)
        if equal == total > 0:  # without a common number nothing shows that it is safe
            reports.merge(merged, old)
            seen = {filing["accn"] for filing in filings}
            filings += [f for f in needed(files, old_cik) if f["accn"] not in seen]
    read = []
    for filing in filings:
        try:
            body = files.report(filing)
            read.append(reports.read_report(body, filing["cik"], filing["form"], filing["filed"]))
        except NotFoundError, reports.OtherCompanyError:
            continue  # its values stay empty
    for report in read:
        reports.merge(merged, report["company"])
    found = facts.measure(merged, since)
    found["classes"] = reports.class_facts(read, since)
    found["eps_classes"] = {}
    for key, by_period in found["classes"]["eps"].items():
        ttm = facts.last_twelve_months(by_period)
        if "value" in ttm and facts.is_fresh(str(ttm["end"]), since):
            found["eps_classes"][key] = ttm["value"]
    return found


def needed(files: Files, cik: int) -> list[Json]:
    """The newest report, and the newest 10-K because it has the EPS of a year."""
    filings = files.filings(cik)
    years = [filing for filing in filings if filing["form"] in ("10-K", "10-KT")][:1]
    return filings[:1] + [filing for filing in years if filing not in filings[:1]]

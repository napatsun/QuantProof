"""All values of one company: the API first, then the reports that it does not have."""

import copy
from datetime import date

from pipelines.providers.sec_edgar import _facts as facts
from pipelines.providers.sec_edgar import _reports as reports
from pipelines.providers.sec_edgar import _rules as rules
from pipelines.providers.sec_edgar._client import Files, NotFoundError, since_report
from pipelines.providers.sec_edgar._facts import Json
from pipelines.providers.sec_edgar._rules import Row

PREDECESSORS = {"SYY": 96021, "XOM": 34088}  # new holding companies, checked by hand on EDGAR


class NoReportError(Exception):
    """The company has never filed a 10-K or a 10-Q."""


def values(files: Files, symbol: str, cik: int, classes: list[Row], approvals: list[Row]) -> Json:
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
    known = [row for row in classes if int(row["cik"]) == cik]
    accession = filings[0]["accn"] if filings else ""
    count, equity = rules.shares(found, symbol, known), found["equity"]
    return {
        "filing": filings[0] if filings else None,
        "shares": rules.hold(count, symbol, accession, approvals),
        "eps": rules.eps(found, symbol, known),
        "equity": {"value": equity["value"]}
        if equity["state"] == "ok"
        else {"reason": "NO_EQUITY"},
        "debt": rules.debt(found),
        "common": rules.common(found),
        # Before any approval. It finds treasury shares below the 10%.
        "cover_to_balance": count["company"] / count["balance"] if count.get("balance") else None,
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

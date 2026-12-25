"""One row of `fundamentals`, with a reason for each empty value and the warnings of the others."""

from dataclasses import dataclass
from datetime import date
from typing import Any

from app.db.approvals import Approval

from pipelines.providers.sec_edgar._client import link
from pipelines.providers.sec_edgar._cover import (
    AMBIGUOUS,
    CLASSES,
    FOUND,
    NOT_FETCHED,
    NOT_READ,
    NOTHING,
    Cover,
)
from pipelines.providers.sec_edgar._facts import Json
from pipelines.providers.sec_edgar._rules import FAR, warning

HELD = ("FAR_FROM_AVERAGE", "APPROVAL_EXPIRED", "APPROVAL_REVOKED")  # empty until the owner decides
AFTER_MERGER = "SHARES_AFTER_MERGER"
DEBT_WARNING = "DEBT_MAY_BE_INCOMPLETE"  # on every value: 2 of 26 were wrong in decision 0006


@dataclass(frozen=True)
class Draft:
    """What the owner needs to check a held share count. It approves nothing."""

    symbol: str
    accession: str
    cover: float
    as_of: date
    average: float | None
    proposed: float | None
    """None if this report does not say how many shares to leave out."""
    method: str
    url: str
    seen: str
    """What the reading of the cover found, see `_cover`."""

    def difference(self) -> str:
        """Of the cover from the average of the quarter."""
        if not self.average:
            return "no average to compare with"
        times = self.cover / self.average
        if not 1 / 500 < times < 500:
            return "the average is in another unit"
        return f"{times - 1:+.1%} from the average {self.average:,.0f}"


@dataclass(frozen=True)
class Fundamentals:
    symbol: str
    cik: int
    columns: dict[str, Any]
    """The columns of the table, without the instrument."""
    draft: Draft | None
    new_approval: Approval | None = None
    """What the cover of this report approved, to be stored with the row."""


def make(symbol: str, cik: int, found: Json) -> Fundamentals:
    filing, shares = found["filing"], found["shares"]
    equity, debt = found["equity"], found["debt"]
    common, income = found["common"]["equity"], found["common"]["income"]
    notes: dict[str, Json] = {}

    def value(column: str, part: Json, key: str = "value", **more: Any) -> float | None:
        warnings = [w for w in (*part.get("warnings", []), *more.pop("warnings", []))]
        if "reason" in part:
            notes[column] = {"empty": part["reason"], **more}
            return None
        if warnings or more:
            notes[column] = {**({"warnings": warnings} if warnings else {}), **more}
        return float(part[key])

    def ratio(column: str, top: Json, base: Json) -> float | None:
        """The warnings of both sides stay with the ratio, and so does the first reason."""
        empty = AFTER_MERGER if shares.get("after_merger") else top.get("reason")
        empty = empty or base.get("reason")
        if not empty and base["value"] <= 0:
            empty = "EQUITY_NOT_POSITIVE"
        if empty:
            notes[column] = {"empty": empty}
            return None
        if warnings := merged(top, base):
            notes[column] = {"warnings": warnings}
        return float(top["value"] / base["value"])

    if "value" in debt:
        debt = {**debt, "warnings": [warning(DEBT_WARNING), *debt["warnings"]]}
    details: Json = {}
    waits = None
    if shares.get("held"):
        last = shares["last"]
        waits = draft(symbol, found)
        details = {
            "cover": waits.cover,
            "cover_as_of": str(waits.as_of),
            "average": waits.average,
            "proposed": waits.proposed,
            "method": waits.method,
            "url": waits.url,
            "last_approved": last
            and {
                "shares": last.use_shares,
                "accession": last.accession,
                "approved_at": str(last.decided_at.date()),
            },
        }
    apart = found["cover_to_balance"]
    if apart and 0.02 < abs(apart - 1) <= FAR:  # to look at, the value stays
        details["cover_to_balance"] = apart
    left_out = {k: equity[k] for k in ("total", "left_out", "lines") if k in equity}
    columns = {
        "as_of": date.fromisoformat((filing or found["last_filing"])["end"]),
        "shares_outstanding": value("shares_outstanding", shares, "company", **details),
        "eps_ttm": value("eps_ttm", found["eps"]),
        "equity": value("equity", equity, **left_out),
        "debt": value("debt", debt),
        "roe": ratio("roe", income, common),
        "debt_to_equity": ratio("debt_to_equity", debt, equity),
        "source": "sec_edgar",
        "class_shares": value("class_shares", shares, "symbol"),
        "common_equity": value("common_equity", common),
        "common_income_ttm": value("common_income_ttm", income),
        "accession": filing["accn"] if filing else None,
        "filed_at": date.fromisoformat(filing["filed"]) if filing else None,
        "shares_as_of": date.fromisoformat(shares["as_of"]) if shares.get("as_of") else None,
        "notes": notes,
    }
    # Ratios with a price are calculated later. What the report says about them is known now.
    if shares.get("after_merger"):
        notes["pe_ttm"] = {"empty": AFTER_MERGER}
    if empty := (shares.get("after_merger") and AFTER_MERGER) or common.get("reason"):
        notes["pb"] = {"empty": empty}
    elif common["value"] <= 0:
        notes["pb"] = {"empty": "EQUITY_NOT_POSITIVE"}
    elif shares.get("reason"):
        notes["pb"] = {"empty": shares["reason"]}
    elif warnings := merged(shares, common):
        notes["pb"] = {"warnings": warnings}
    return Fundamentals(symbol, cik, columns, waits, shares.get("new_approval"))


def merged(*parts: Json) -> list[Json]:
    """The warnings of all parts, each once."""
    found: list[Json] = []
    for part in parts:
        found += [w for w in part.get("warnings", []) if w not in found]
    return found


def draft(symbol: str, found: Json) -> Draft:
    """Only numbers of this report. A number of an older one is never proposed."""
    shares, filing = found["shares"], found["filing"]
    cover, average, last = shares["cover"], shares["compare"], shares["last"]
    seen: Cover = shares["seen"]
    treasury = found["treasury"] if found["treasury_as_of"] == shares["as_of"] else None
    proposed = None
    if seen.state == FOUND:
        proposed = cover - (seen.left_out or 0)
        method = f"the cover says: {seen.words}"
    elif last and last.use_shares == last.cover_shares:
        proposed = cover
        method = f"the cover as it is, like the approval of {last.accession}"
        if last.unvested_shares:
            method += "; the number of unvested shares was NOT FOUND, read it in the report"
        if last.ratios == "after_merger":
            method += "; check if this report is of after the merger"
    elif (
        treasury
        and average
        and found["one_class"]
        and abs((cover - treasury) / average - 1) <= FAR
        and cover > average
    ):
        proposed = cover - treasury
        method = f"the cover without {treasury:.0f} shares held by the company on the same day"
    else:
        method = f"NOT FOUND: {NO_PROPOSAL[seen.state]}, read the report"
    return Draft(
        symbol=symbol,
        accession=filing["accn"],
        cover=cover,
        as_of=date.fromisoformat(shares["as_of"]),
        average=average,
        proposed=proposed,
        method=method,
        url=link(filing),
        seen=seen.state,
    )


NO_PROPOSAL = {
    NOTHING: "the cover does not say that shares are left out",
    AMBIGUOUS: "the words of the cover are not clear",
    NOT_READ: "the count is not in the text of the cover",
    NOT_FETCHED: "the report could not be read now",
    CLASSES: "the company has several classes of shares",
}

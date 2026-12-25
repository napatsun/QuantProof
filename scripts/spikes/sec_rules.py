"""Spike: the rules of docs/decisions/0006 on the SEC files that open_data_check.py has read.

uv run python scripts/spikes/sec_rules.py            # from the cache, no network
uv run python scripts/spikes/sec_rules.py --sample   # reads the reports of the sample from sec.gov

A value that breaks a rule is empty and has a reason. No value is replaced by an estimate.
"""

import argparse
import csv
import json
import random
import sys
from collections.abc import Iterable
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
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
SEED = 20261225
# Groups that a wrong rule would hurt most. The rest of the sample is from all other members.
GROUPS = {
    "bank": (3, "BAC C CFG FITB HBAN JPM KEY MTB PNC RF TFC USB WFC"),
    "utility": (3, "AEE AEP CEG CMS D DTE DUK ES ETR EVRG EXC FE LNT NEE PEG PPL SO SRE WEC XEL"),
    "REIT": (3, "AMT AVB EQIX EQR ESS KIM O PLD PSA REG SPG VICI VTR WELL"),
    "classes": (5, "BF.B BRK.B DELL FOXA GOOG GOOGL HSY MA META NKE NWS PLTR TSN UPS V"),
    "split": (3, "APH BKNG CRWD DD HON KLAC MNST NFLX NOW TPL"),
}
OTHERS = 7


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
        }
    if not counts:
        return {"reason": "no share count of the newest report"}
    if len(counts) == 1 and not known:
        number = next(iter(counts.values()))
        return {"company": number, "symbol": number, "compare": one["basic"] or one["balance"]}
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
            return {
                **result,
                "company": result["company"] * scale,
                "symbol": float(row["use_shares"]),
            }
    if not result["compare"]:
        return {"reason": "nothing to compare the share count with"}
    if far(result["company"], result["compare"]):
        ratio = result["company"] / result["compare"]
        return {"reason": "more than 10% from the average", "ratio": ratio, **result, "held": True}
    return result


def eps(found: Json, symbol: str, known: list[dict[str, str]]) -> Json:
    if found["eps"]["state"] == "ok":
        return {"value": found["eps"]["value"]}
    by_class = found.get("eps_classes") or {}
    own = [row["class"] for row in known if row["listed_as"] == symbol]
    own = own or [found["classes"]["symbols"].get(sec.plain(symbol))] if by_class else own
    if own and own[0] in by_class:
        return {"value": by_class[own[0]]}
    return {"reason": "no EPS of the listed class" if by_class else "no EPS of 12 months"}


def debt(found: Json) -> Json:
    """The first three formulas and a separate line of short-term borrowing. Unknown is not 0."""
    data = found["debt"]
    if data["path"] not in sec.DEBT_WHOLE:
        return {"reason": data["path"]}
    if "two formulas differ by 1.1 times or more" in data["flags"]:
        return {"reason": "two formulas disagree"}
    if data["path"] == sec.DEBT_WHOLE[0] or "DebtCurrent" in data["names"]:
        return {"value": data["value"]}
    if data["short"] is None:
        return {"value": data["value"], "warning": NO_SHORT_TERM}
    return {"value": data["value"] + data["short"]}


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


def sample(good: list[str]) -> dict[str, list[str]]:
    """The same symbols in every run. Only members with all four values."""
    pick = random.Random(SEED)  # noqa: S311
    chosen = {
        group: sorted(pick.sample([s for s in names.split() if s in good], count))
        for group, (count, names) in GROUPS.items()
    }
    named = {s for _, names in GROUPS.values() for s in names.split()}
    chosen["other"] = sorted(pick.sample([s for s in sorted(good) if s not in named], OTHERS))
    return chosen


def summary(found: dict[str, Json]) -> Json:
    def reasons(kind: str) -> dict[str, str]:
        groups: dict[str, list[str]] = {}
        for symbol, value in found.items():
            if "reason" in value[kind]:
                groups.setdefault(value[kind]["reason"], []).append(symbol)
        return {reason: sec.listing(symbols) for reason, symbols in groups.items()}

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
        NO_SHORT_TERM: sum("warning" in v["debt"] for v in found.values()),
    }


def read_sample(files: sec.Files, symbols: list[str], numbers: dict[str, int]) -> dict[str, str]:
    """The newest report and the newest 10-K as the company wrote them."""

    def read(symbol: str) -> str:
        cik = numbers[symbol]
        try:
            for filing in files.needed(cik, True):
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
    result["sample"] = sample(good)
    if args.sample:
        email = (dotenv_values(args.env_file).get("SEC_CONTACT_EMAIL") or "").strip()
        print(f"SEC_CONTACT_EMAIL: {'set' if email else 'empty'}")
        if not email:
            return 1
        symbols = [s for group in result["sample"].values() for s in group] + list(result["held"])
        try:
            files = sec.Files(sec.make_sec_fetch(f"personal-research {email}"), sec.SEC_CACHE)
            result["read"] = sec.tally(read_sample(files, symbols, numbers).values())
        except Exception as error:  # a traceback could contain the email
            sys.exit(f"stopped: {type(error).__name__} while reading the sample")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())

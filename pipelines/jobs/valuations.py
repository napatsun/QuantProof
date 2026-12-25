"""`valuations_latest` from the reports and the prices in the database (spec 06, section 3)."""

from collections import defaultdict
from datetime import date, timedelta
from typing import Any

from app.db.write import stage, upsert
from sqlalchemy import Connection, text

from pipelines.jobs._dividend_basis import Basis, ExDate, find_basis
from pipelines.jobs._ratios import (
    DIVIDEND_MISMATCH,
    NOT_POSSIBLE,
    PRICE_FLAGGED,
    YIELD_DAYS,
    Change,
    Listing,
    Payment,
    Price,
    Values,
    beta,
    check_dividends,
    dividend_yield,
    ratios,
)
from pipelines.jobs._report import Report
from pipelines.jobs._runs import FAILED, PARTIAL, JobError, recorded
from pipelines.providers.alpaca import NAME

JOB, PROVIDER = "valuations", "calculated"
MARKET = "SPY"
RECENT = timedelta(days=500)  # more than 253 sessions and more than 365 days
COLUMNS = [
    *("instrument_id", "as_of", "market_cap", "class_market_cap", "pe_ttm", "pb", "beta"),
    *("dividend_yield", "pays_dividend", "sources", "notes"),
]
SHOWN = ("market_cap", "class_market_cap", "pe_ttm", "pb", "beta", "dividend_yield")

MEMBERS = """
    SELECT i.id, i.symbol, i.provider_ids ->> 'sec_edgar' AS cik,
      (SELECT max(date) FROM prices_daily p WHERE p.instrument_id = i.id) AS last
    FROM instruments i
    WHERE NOT i.is_demo AND EXISTS (
      SELECT 1 FROM universe_members m WHERE m.instrument_id = i.id
        AND m.universe_code = 'SP500' AND m.valid_from <= :today
        AND (m.valid_to IS NULL OR m.valid_to >= :today))
    ORDER BY i.symbol
"""
REPORTS = """
    SELECT DISTINCT ON (instrument_id) * FROM fundamentals
    WHERE instrument_id = ANY(:ids) AND source = 'sec_edgar'
    ORDER BY instrument_id, as_of DESC
"""
# Each dividend with a later split, and the two days of prices around its ex-date. A split on the
# same day is left out: it is not known which of them came first.
EX_DATES = """
    SELECT d.amount, s.ratio, before.close AS close_before, before.adj_close AS adjusted_before,
      p.close, p.adj_close AS adjusted
    FROM corporate_events d
    JOIN instruments i ON i.id = d.instrument_id AND NOT i.is_demo
    JOIN prices_daily p ON p.instrument_id = d.instrument_id AND p.date = d.event_date
    CROSS JOIN LATERAL (
      SELECT close, adj_close FROM prices_daily
      WHERE instrument_id = d.instrument_id AND date < d.event_date ORDER BY date DESC LIMIT 1
    ) before
    CROSS JOIN LATERAL (
      SELECT exp(sum(ln(e.amount))) AS ratio FROM corporate_events e
      WHERE e.instrument_id = d.instrument_id AND e.type = 'split' AND e.source = :source
        AND e.event_date > d.event_date
        AND e.event_date <= (SELECT max(date) FROM prices_daily
                             WHERE instrument_id = d.instrument_id)
    ) s
    WHERE d.type = 'ex_dividend' AND d.source = :source AND s.ratio IS NOT NULL
      AND NOT EXISTS (
        SELECT 1 FROM corporate_events e WHERE e.instrument_id = d.instrument_id
          AND e.type IN ('split', 'spin_off', 'stock_dividend') AND e.event_date = d.event_date)
"""


def dividend_basis(connection: Connection) -> Basis:
    rows = connection.execute(text(EX_DATES), {"source": NAME})
    return find_basis(ExDate(**row) for row in rows.mappings())


def calculate(connection: Connection, today: date) -> Report:
    """All values of every member of the index, without the network."""
    with recorded(connection, JOB, PROVIDER) as run:
        report = Report(run)
        members = connection.execute(text(MEMBERS), {"today": today}).all()
        if not members:
            raise JobError("there are no members of the S&P 500: run `qts ingest reference` first")
        newest = max((member.last for member in members if member.last), default=None)
        if newest is None:
            raise JobError("there are no prices: run `qts ingest prices` first")
        ids = [member.id for member in members]
        found = connection.execute(text(REPORTS), {"ids": ids}).mappings()
        reports = {row["instrument_id"]: dict(row) for row in found}
        prices = _prices(connection, ids)
        changes, payments = _events(connection, ids)
        gaps = _gaps(connection, ids)
        basis = dividend_basis(connection)
        market = {row.date: row for row in _market(connection)}

        companies: dict[str, list[Any]] = defaultdict(list)
        for member in members:
            companies[member.cik or member.symbol].append(member)
        rows = []
        for company in companies.values():
            listings = []
            for member in company:
                last = prices[member.id].get(member.last)
                price = Price(last.date, last.close, last.quality_flag > 0) if last else None
                listings.append(
                    Listing(member.symbol, reports.get(member.id), price, changes[member.id])
                )
            values = ratios(listings)
            for member, listing in zip(company, listings, strict=True):
                own = values[member.symbol]
                pays = _without_report(
                    report,
                    member.symbol,
                    own,
                    listing.price,
                    prices[member.id],
                    market,
                    payments[member.id],
                    changes[member.id],
                    gaps[member.id],
                    basis.answer,
                )
                sources = [NAME, "sec_edgar"] if listing.report else [NAME]
                day = listing.price.day if listing.price else newest
                shown = [own.columns[name] for name in SHOWN]
                rows.append((member.id, day, *shown, pays, sources, own.notes))
                run.received += listing.price is not None
                _describe(report, member.symbol, own)
        changed = upsert(connection, "valuations_latest", COLUMNS, rows, key=COLUMNS[:1])
        staged = stage(connection, "valuations_latest", COLUMNS, rows)
        # A company that left the index has no new reports, so its old ratios are not kept.
        changed += connection.execute(
            text(
                "DELETE FROM valuations_latest t USING instruments i "  # noqa: S608 - a constant
                "WHERE i.id = t.instrument_id AND NOT i.is_demo AND NOT EXISTS "
                f"(SELECT 1 FROM {staged} n WHERE n.instrument_id = t.instrument_id)"
            )
        ).rowcount
        run.expected, run.data_through = len(members), newest
        if run.received < run.expected:
            run.status = PARTIAL if run.received else FAILED
            run.error = f"{run.expected - run.received} of {run.expected} symbols without a price"
        filled = (
            f"{name} {sum(row[2 + place] is not None for row in rows):,}"
            for place, name in enumerate(SHOWN)
        )
        report.facts += [
            f"values: {', '.join(filled)}",
            f"rows added, changed or deleted: {changed:,}",
            *basis.lines(),
        ]
    return report


def _without_report(
    report: Report,
    symbol: str,
    values: Values,
    price: Price | None,
    prices: dict[date, Any],
    market: dict[date, Any],
    payments: list[Payment],
    changes: list[Change],
    gaps: list[Any],
    basis: str | None,
) -> bool | None:
    """Beta and yield. Returns if the company pays a dividend, and None if nobody knows."""
    if price is None:
        values.empty("beta", "NO_PRICE")
        values.empty("dividend_yield", "NO_PRICE")
        return None
    days = {day: row.adj_close for day, row in prices.items()}
    index = {day: row.adj_close for day, row in market.items() if day <= price.day}
    number = beta(days, index)
    if number is None:
        values.empty("beta", "TOO_FEW_RETURNS" if market else "NO_MARKET_PRICES")
    else:
        used = sorted(days.keys() & index.keys())[-253:]
        flagged = any(prices[day].quality_flag or market[day].quality_flag for day in used)
        values.put("beta", number, [PRICE_FLAGGED] if flagged else [])

    paid = dividend_yield(price, payments, changes, basis)
    recent = [gap for gap in gaps if gap.gap_end > price.day - YIELD_DAYS]
    if paid.value is None:
        values.empty("dividend_yield", paid.reason or "SPLIT_DIVIDEND_UNCLEAR")
        first = price.day - YIELD_DAYS
        return True if any(first < one.ex_date <= price.day for one in payments) else None
    warnings = [
        {
            "code": "DIVIDEND_GAP",
            "args": {
                "symbol": symbol,
                "start": str(gap.gap_start),
                "end": str(gap.gap_end),
                "missing": gap.missing_count,
            },
        }
        for gap in recent
    ]
    both = {day: (row.close, row.adj_close) for day, row in prices.items()}
    check = check_dividends(price, both, payments, changes, basis)
    if check == NOT_POSSIBLE:
        report.add(NOT_POSSIBLE, symbol)
    elif check:
        warnings.append(DIVIDEND_MISMATCH)
    values.put("dividend_yield", paid.value, warnings, [PRICE_FLAGGED] if price.flagged else [])
    return True if paid.value > 0 else None if recent or check else False


def _describe(report: Report, symbol: str, values: Values) -> None:
    for column, note in values.notes.items():
        if "empty" in note:
            report.add(f"{column} empty {note['empty']}", symbol)
        for warning in note.get("warnings", []):
            report.add(f"{column} warning {warning['code']}", symbol)


def _prices(connection: Connection, ids: list[int]) -> dict[int, dict[date, Any]]:
    """The last days of each instrument, counted from its own last one."""
    rows = connection.execute(
        text(
            "SELECT p.instrument_id, p.date, p.close, p.adj_close, p.quality_flag "
            "FROM prices_daily p JOIN (SELECT instrument_id, max(date) AS last "
            "FROM prices_daily WHERE instrument_id = ANY(:ids) GROUP BY 1) l "
            "ON l.instrument_id = p.instrument_id AND p.date > l.last - :days"
        ),
        {"ids": ids, "days": RECENT.days},
    )
    found: dict[int, dict[date, Any]] = {number: {} for number in ids}
    for row in rows:
        found[row.instrument_id][row.date] = row
    return found


def _market(connection: Connection) -> list[Any]:
    return list(
        connection.execute(
            text(
                "SELECT date, adj_close, quality_flag FROM prices_daily JOIN instruments i "
                "ON i.id = instrument_id WHERE i.symbol = :symbol AND i.market = 'US' "
                "AND NOT i.is_demo"
            ),
            {"symbol": MARKET},
        )
    )


def _events(
    connection: Connection, ids: list[int]
) -> tuple[dict[int, list[Change]], dict[int, list[Payment]]]:
    changes: dict[int, list[Change]] = {number: [] for number in ids}
    payments: dict[int, list[Payment]] = {number: [] for number in ids}
    for row in connection.execute(
        text(
            "SELECT instrument_id, type, event_date, amount, currency FROM corporate_events "
            "WHERE instrument_id = ANY(:ids) AND source = :source AND type IN "
            "('split', 'stock_dividend', 'spin_off', 'ex_dividend') ORDER BY event_date, type"
        ),
        {"ids": ids, "source": NAME},
    ):
        if row.type == "ex_dividend":
            payment = Payment(row.event_date, row.amount, row.currency or "USD")
            payments[row.instrument_id].append(payment)
        else:
            changes[row.instrument_id].append(Change(row.type, row.event_date, row.amount))
    return changes, payments


def _gaps(connection: Connection, ids: list[int]) -> dict[int, list[Any]]:
    found: dict[int, list[Any]] = {number: [] for number in ids}
    for row in connection.execute(
        text(
            "SELECT instrument_id, gap_start, gap_end, missing_count FROM data_gaps "
            "WHERE instrument_id = ANY(:ids) AND kind = 'dividend' ORDER BY gap_start"
        ),
        {"ids": ids},
    ):
        found[row.instrument_id].append(row)
    return found

"""Search, one instrument and its prices (spec 05, section 3)."""

from bisect import bisect_left
from collections.abc import Sequence
from datetime import date, datetime

import pandas as pd

from app.db.indicators import WARM_UP, series
from app.db.read import Reader, Row
from app.errors import NOT_FOUND, ApiError
from app.schemas import Envelope, Model, Note, Notes, WarningItem
from app.services.answers import NO_PRICE, NO_VALUE, explain, freshness, meta, sources_of

DEBT_WARNING = {"code": "DEBT_MAY_BE_INCOMPLETE", "args": {}}
OF_DEBT = ("debt", "debt_to_equity")


class Found(Model):
    id: int
    symbol: str
    name_en: str
    name_th: str | None
    asset_class: str
    market: str
    currency: str
    sector: str | None


class SearchResult(Model):
    items: list[Found]


NAMES = "id, symbol, name_en, name_th, asset_class, market, currency, sector"
SEARCH = f"""
    SELECT {NAMES}, sources FROM instruments
    WHERE is_active AND (symbol ILIKE :start OR name_en ILIKE :part OR name_th ILIKE :part)
    ORDER BY upper(symbol) <> upper(:exact), NOT symbol ILIKE :start, symbol LIMIT :limit
"""  # noqa: S608 - constants


def search(reader: Reader, words: str, limit: int) -> Envelope[SearchResult]:
    plain = words.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
    rows = reader.all(SEARCH, exact=words, start=f"{plain}%", part=f"%{plain}%", limit=limit)
    sources = sources_of(*(row.pop("sources") for row in rows))
    items = [Found(**row) for row in rows]
    return Envelope(data=SearchResult(items=items), meta=meta(reader.is_demo, sources))


class LastPrice(Model):
    as_of: date
    close: float
    quality_flag: int


class Fundamentals(Model):
    """From the reports only."""

    as_of: date
    source: str
    shares_outstanding: float | None
    class_shares: float | None
    eps_ttm: float | None
    equity: float | None
    common_equity: float | None
    common_income_ttm: float | None
    debt: float | None
    roe: float | None
    debt_to_equity: float | None
    accession: str | None
    filed_at: date | None
    shares_as_of: date | None
    notes: Notes


class Valuation(Model):
    """Reports and prices together."""

    as_of: date
    market_cap: float | None
    class_market_cap: float | None
    pe_ttm: float | None
    pb: float | None
    beta: float | None
    dividend_yield: float | None
    pays_dividend: bool | None
    notes: Notes


class DividendGap(Model):
    start: date
    end: date
    missing: int


class Instrument(Found):
    calendar: str
    periods_per_year: int
    is_active: bool
    price: LastPrice | None
    fundamentals: Fundamentals | None
    valuation: Valuation | None
    dividend_gaps: list[DividendGap]
    notes: Notes
    """Why one of the parts is empty."""


INSTRUMENT = f"""
    SELECT {NAMES}, calendar, periods_per_year, is_active, sources FROM instruments WHERE id = :id
"""  # noqa: S608 - constants
LAST_PRICE = """
    SELECT date AS as_of, close, quality_flag, source FROM prices_daily
    WHERE instrument_id = :id ORDER BY date DESC LIMIT 1
"""
FUNDAMENTALS = "SELECT * FROM fundamentals WHERE instrument_id = :id ORDER BY as_of DESC LIMIT 1"
VALUATION = "SELECT * FROM valuations_latest WHERE instrument_id = :id"
GAPS = """
    SELECT gap_start AS start, gap_end AS end, missing_count AS missing, source FROM data_gaps
    WHERE instrument_id = :id AND kind = 'dividend' ORDER BY gap_start
"""


def instrument(reader: Reader, instrument_id: int, now: datetime) -> Envelope[Instrument]:
    row = _instrument(reader, instrument_id)
    price = reader.first(LAST_PRICE, id=instrument_id)
    report = reader.first(FUNDAMENTALS, id=instrument_id)
    ratios = reader.first(VALUATION, id=instrument_id)
    gaps = reader.all(GAPS, id=instrument_id)
    sources = sources_of(
        row.pop("sources"),
        price and price.pop("source"),
        report and report["source"],
        ratios and ratios["sources"],
        *(gap.pop("source") for gap in gaps),
    )
    company = row["asset_class"] == "equity"
    parts = {"price": price, "fundamentals": report, "valuation": ratios}
    reasons = {"price": {"empty": NO_PRICE}}
    if not company:
        reasons |= {name: {"empty": "NOT_APPLICABLE"} for name in ("fundamentals", "valuation")}
    elif report is None:
        reasons["fundamentals"] = {"empty": "NO_REPORT"}
    data = Instrument(
        **row,
        price=LastPrice(**price) if price else None,
        fundamentals=_fundamentals(reader, report) if report else None,
        valuation=_valuation(ratios) if ratios else None,
        dividend_gaps=[DividendGap(**gap) for gap in gaps],
        notes=explain(parts, {name: reasons.get(name, {}) for name in parts if not parts[name]}),
    )
    warnings = [
        WarningItem(
            code="DIVIDEND_GAP",
            args={"symbol": data.symbol, **gap.model_dump(mode="json")},
        )
        for gap in data.dividend_gaps
    ]
    day = price["as_of"] if price else None
    days = [day, ratios["as_of"]] if ratios else [day]
    fresh = freshness(reader, days, row["calendar"], now)
    return Envelope(data=data, meta=meta(reader.is_demo, sources, day, fresh, warnings))


def _instrument(reader: Reader, instrument_id: int) -> Row:
    row = reader.first(INSTRUMENT, id=instrument_id)
    if row is None:  # the same answer for an instrument that the caller may not see
        raise ApiError(NOT_FOUND)
    return row


def _fundamentals(reader: Reader, row: Row) -> Fundamentals:
    values = {name: row[name] for name in Fundamentals.model_fields if name != "notes"}
    notes = explain(values, row["notes"], "SIMULATED" if reader.is_demo else NO_VALUE)
    for name in OF_DEBT:  # with every value, also one that was stored without it
        if values[name] is not None:
            note = notes.setdefault(name, {})
            stored = note.get("warnings", [])
            if all(one["code"] != DEBT_WARNING["code"] for one in stored):
                note["warnings"] = [DEBT_WARNING, *stored]
    return Fundamentals(**values, notes=notes)


def _valuation(row: Row) -> Valuation:
    values = {name: row[name] for name in Valuation.model_fields if name != "notes"}
    notes = dict(row["notes"])
    if values["pays_dividend"] is None:  # not known for the same reason as the yield
        paid = notes.get("dividend_yield", {})
        codes = [paid.get("empty"), *(one["code"] for one in paid.get("warnings", []))]
        notes["pays_dividend"] = {"empty": next(filter(None, codes), NO_VALUE)}
    return Valuation(**values, notes=explain(values, notes))


class Bar(Model):
    date: date
    open: float
    high: float
    low: float
    close: float
    volume: int | None
    quality_flag: int


class Prices(Model):
    instrument_id: int
    symbol: str
    currency: str
    rows: list[Bar]
    indicators: dict[str, list[float | None]]
    """Each list has one value for each of the rows."""
    notes: Notes
    """Why a list, or `volume`, has empty values, and in how many of the rows."""


BARS = """
    SELECT date, open, high, low, close, volume, quality_flag, source FROM prices_daily
    WHERE instrument_id = :id ORDER BY date
"""


def prices(
    reader: Reader,
    instrument_id: int,
    first: date | None,
    last: date | None,
    names: Sequence[str],
    now: datetime,
) -> Envelope[Prices]:
    row = _instrument(reader, instrument_id)
    bars = reader.all(BARS, id=instrument_id)
    sources = sources_of(row["sources"], *(bar.pop("source") for bar in bars))
    days = [bar["date"] for bar in bars]
    start = bisect_left(days, first) if first else 0
    end = len(days) if last is None else bisect_left(days, date.fromordinal(last.toordinal() + 1))

    # From the whole history, so that a value does not depend on the days that were asked for.
    index = pd.Index(days)
    close = pd.Series([bar["close"] for bar in bars], index=index, dtype=float)
    volume = pd.Series([bar["volume"] for bar in bars], index=index, dtype=float)
    indicators: dict[str, list[float | None]] = {}
    notes: Notes = {}
    for name in names:
        values = series(name, close, volume) if bars else close
        found = [None if pd.isna(value) else float(value) for value in values[start:end]]
        indicators[name] = found
        if missing := found.count(None):
            unknown = name == "vol_ratio20" and volume[:end].isna().any()
            late = missing > max(0, min(end, _warm_up(name)) - start)  # the volume was 0
            reason = "NO_VOLUME" if unknown or late else "WARM_UP"
            notes[name] = Note.model_validate({"empty": reason, "days": missing})
    shown = bars[start:end]
    if missing := sum(bar["volume"] is None for bar in shown):
        notes["volume"] = Note.model_validate({"empty": "NO_VOLUME", "days": missing})

    day = days[-1] if days else None
    return Envelope(
        data=Prices(
            instrument_id=row["id"],
            symbol=row["symbol"],
            currency=row["currency"],
            rows=[Bar(**bar) for bar in shown],
            indicators=indicators,
            notes=notes,
        ),
        meta=meta(reader.is_demo, sources, day, freshness(reader, [day], row["calendar"], now)),
    )


def _warm_up(name: str) -> int:
    """How many days at the start have no value."""
    if name.startswith("ema"):
        return WARM_UP * int(name.removeprefix("ema")) - 1
    return {"rsi14": 14, "vol_ratio20": 20}[name]

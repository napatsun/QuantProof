"""The market heatmap (spec 01, F-01)."""

from datetime import date, datetime
from typing import Any, Literal

from app.db.read import Reader
from app.errors import NOT_FOUND, ApiError
from app.schemas import Envelope, Freshness, Model, Notes
from app.services.answers import NO_PRICE, explain, freshness, meta, sources_of

Period = Literal["1d", "1w", "1m", "ytd"]
RETURNS: dict[Period, str] = {"1d": "ret_1d", "1w": "ret_1w", "1m": "ret_1m", "ytd": "ret_ytd"}
NO_BASE_PRICE = "NO_BASE_PRICE"  # spec 06, section 2.1


class Universe(Model):
    code: str
    name_en: str
    name_th: str


class Cell(Model):
    instrument_id: int
    symbol: str
    name_en: str
    name_th: str | None
    sector: str | None
    as_of: date | None
    """Of the price and the change."""
    freshness: Freshness
    price: float | None
    change: float | None
    class_market_cap: float | None
    """Of the shares of this symbol, so that a company with two symbols is not counted twice."""
    market_cap_as_of: date | None
    notes: Notes


class Counts(Model):
    members: int
    without_change: int
    without_market_cap: int
    incomplete: int
    """Without at least one of the two."""


class Heatmap(Model):
    universe: Universe
    period: Period
    counts: Counts
    items: list[Cell]


UNIVERSE = "SELECT code, name_en, name_th FROM universes WHERE code = :code"
CELLS = """
    SELECT i.id AS instrument_id, i.symbol, i.name_en, i.name_th, i.sector, i.calendar,
      i.sources AS named_by, n.as_of, n.{column} AS change, n.sources AS change_sources,
      p.close AS price, p.source AS price_source,
      v.class_market_cap, v.as_of AS market_cap_as_of, v.sources AS cap_sources, v.notes
    FROM instruments i
    LEFT JOIN indicators_latest n ON n.instrument_id = i.id
    LEFT JOIN prices_daily p ON p.instrument_id = i.id AND p.date = n.as_of
    LEFT JOIN valuations_latest v ON v.instrument_id = i.id
    WHERE i.is_active AND EXISTS (
      SELECT 1 FROM universe_members m WHERE m.instrument_id = i.id AND m.universe_code = :code
        AND m.valid_from <= :today AND (m.valid_to IS NULL OR m.valid_to >= :today))
    ORDER BY i.sector, v.class_market_cap DESC NULLS LAST, i.symbol
"""


def heatmap(reader: Reader, code: str | None, period: Period, now: datetime) -> Envelope[Heatmap]:
    code = code or ("DEMO" if reader.is_demo else "SP500")
    universe = reader.first(UNIVERSE, code=code)
    if universe is None:
        raise ApiError(NOT_FOUND)
    rows = reader.all(CELLS.format(column=RETURNS[period]), code=code, today=now.date())
    sources = sources_of(
        *(row[name] for row in rows for name in ("named_by", "change_sources", "cap_sources")),
        *(row["price_source"] for row in rows),
    )
    newest = max((row["as_of"] for row in rows if row["as_of"]), default=None)
    caps = max((row["market_cap_as_of"] for row in rows if row["market_cap_as_of"]), default=None)
    items = [_cell(reader, row, now) for row in rows]
    no_change = [item.change is None for item in items]
    no_cap = [item.class_market_cap is None for item in items]
    counts = Counts(
        members=len(items),
        without_change=sum(no_change),
        without_market_cap=sum(no_cap),
        incomplete=sum(a or b for a, b in zip(no_change, no_cap, strict=True)),
    )
    calendar = rows[0]["calendar"] if rows else "XNYS"
    return Envelope(
        data=Heatmap(universe=Universe(**universe), period=period, counts=counts, items=items),
        meta=meta(
            reader.is_demo, sources, newest, freshness(reader, (newest, caps), calendar, now)
        ),
    )


def _cell(reader: Reader, row: dict[str, Any], now: datetime) -> Cell:
    names = ("instrument_id", "symbol", "name_en", "name_th", "sector", "as_of", "market_cap_as_of")
    shown = {name: row[name] for name in ("price", "change", "class_market_cap")}
    notes: dict[str, Any] = {}
    if row["price"] is None:
        notes["price"] = notes["change"] = {"empty": NO_PRICE}
    elif row["change"] is None:
        notes["change"] = {"empty": NO_BASE_PRICE}
    if note := (row["notes"] or {}).get("class_market_cap"):
        notes["class_market_cap"] = note
    return Cell(
        **{name: row[name] for name in names},
        **shown,
        freshness=freshness(reader, (row["as_of"],), row["calendar"], now),
        notes=explain(shown, notes),
    )

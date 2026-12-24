"""Prices from the database in the form that the backtest reads."""

import pandas as pd
from quanttouchstone.backtest.configs import RATE_SERIES
from quanttouchstone.backtest.validation import Market
from sqlalchemy import Connection, text

__all__ = ["read_market"]

PRICES = ["open", "high", "low", "close", "adj_close"]


def read_market(connection: Connection, instrument_id: int) -> Market:
    """All days of one instrument, and the yearly rates of UST13W if there are any.

    The caller checks whether the user may see this instrument.
    """
    row = connection.execute(
        text("SELECT symbol, currency, periods_per_year FROM instruments WHERE id = :id"),
        {"id": instrument_id},
    ).one_or_none()
    if row is None:
        raise LookupError(f"there is no instrument {instrument_id}")
    prices = connection.execute(
        text(
            "SELECT date, open, high, low, close, adj_close FROM prices_daily "
            "WHERE instrument_id = :id ORDER BY date"
        ),
        {"id": instrument_id},
    ).all()
    rates = connection.execute(
        text("SELECT date, value FROM rates_daily WHERE series = :series ORDER BY date"),
        {"series": RATE_SERIES},
    ).all()
    return Market(
        instrument_id=instrument_id,
        symbol=row.symbol,
        currency=row.currency,
        periods_per_year=row.periods_per_year,
        prices=_by_day(prices, PRICES),
        rates=_by_day(rates, ["value"])["value"] if rates else None,
    )


def _by_day(rows: object, columns: list[str]) -> pd.DataFrame:
    table = pd.DataFrame(rows, columns=["date", *columns])
    table["date"] = pd.to_datetime(table["date"])
    return table.set_index("date").astype("float64")

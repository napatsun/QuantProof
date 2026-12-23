"""Demo market data (spec 03, section 10). Every company, price and news item is made up.

`build_demo_data` returns tables in memory with the column names and units of spec 04. It does
not read the clock, a file or the network, so the same seed gives the same data on every machine.
"""

from dataclasses import dataclass

import pandas as pd

from quanttouchstone.indicators._checks import whole_number
from quanttouchstone.synthetic import _fundamentals, _prices, _sentiment, _universe
from quanttouchstone.synthetic._news import news_items

__all__ = ["COINTEGRATED_PAIRS", "DEFAULT_SEED", "DemoData", "build_demo_data"]

DEFAULT_SEED = 42

# (y, x): the pairs with a spread that returns to its mean.
COINTEGRATED_PAIRS = tuple((pair.y, pair.x) for pair in _prices.PAIRS)


@dataclass(frozen=True)
class DemoData:
    """One table for each field, named as in spec 04, with two differences:

    - `symbol` stands in for `instrument_id`, because the database gives out the ids
    - columns that the database fills in itself (`id`) are left out
    """

    instruments: pd.DataFrame
    universes: pd.DataFrame
    universe_members: pd.DataFrame
    prices_daily: pd.DataFrame
    fundamentals: pd.DataFrame
    valuations_latest: pd.DataFrame
    corporate_events: pd.DataFrame
    sentiment_daily: pd.DataFrame
    news_items: pd.DataFrame
    high_volatility: pd.Series
    """Not a table: True on each weekday that the simulation spent in the high volatility state."""


def build_demo_data(seed: int = DEFAULT_SEED) -> DemoData:
    """Build the whole demo data set. The news and the names are the same for every seed."""
    seed = whole_number("seed", seed, minimum=0)
    instruments = _universe.instruments()

    plan = _fundamentals.plan_companies(seed)
    turbulent = _prices.turbulent_days(seed)
    companies, dividends = _prices.simulate_companies(
        seed, turbulent, plan.dividend_rates, plan.shares
    )
    adjusted = _prices.adjusted_close(companies.close, dividends)
    index = _prices.index_close(companies.close, plan.shares)
    bond = _prices.bond_close(seed)
    accounts = _fundamentals.fundamentals(plan, companies.close[-1])

    return DemoData(
        instruments=instruments,
        universes=_universe.universes(),
        universe_members=_universe.universe_members(),
        prices_daily=_prices.prices_daily(
            companies,
            adjusted,
            index,
            bond,
            _prices.simulate_metals(seed),
            _prices.simulate_coin(seed),
        ),
        fundamentals=accounts,
        valuations_latest=_fundamentals.valuations_latest(
            accounts, companies.close, adjusted, dividends, index
        ),
        corporate_events=_fundamentals.corporate_events(seed, plan, dividends),
        sentiment_daily=_sentiment.sentiment_daily(seed, companies.close, index, bond),
        news_items=news_items(
            dict(zip(instruments["symbol"], instruments["name_en"], strict=True))
        ),
        high_volatility=pd.Series(turbulent, index=_universe.WEEKDAYS, name="high_volatility"),
    )

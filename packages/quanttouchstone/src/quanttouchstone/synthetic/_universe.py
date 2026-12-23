"""The fixed part of the demo data: dates, symbols and names. Nothing here is random."""

from typing import Any

import pandas as pd

SOURCE = "synthetic"
MARKET = "DEMO"
UNIVERSE = "DEMO"
CURRENCY = "USD"

# Fixed, so that the data never depends on the day it is built.
LAST_DATE = pd.Timestamp("2026-12-18")
WEEKDAYS = pd.bdate_range(end=LAST_DATE, periods=1512)
FIRST_DATE = WEEKDAYS[0]
EVERY_DAY = pd.date_range(FIRST_DATE, LAST_DATE)  # DMCOIN trades at weekends too

INDEX = "DMIDX"
BOND = "DMBOND"
GOLD = "DMGOLD"
SILVER = "DMSILVER"
COIN = "DMCOIN"

# (name, Thai name, number of companies)
SECTORS = (
    ("Technology", "เทคโนโลยี", 8),
    ("Health Care", "สุขภาพ", 8),
    ("Financials", "การเงิน", 8),
    ("Consumer", "สินค้าอุปโภคบริโภค", 8),
    ("Industrials", "อุตสาหกรรม", 7),
    ("Energy", "พลังงาน", 7),
    ("Materials", "วัสดุ", 7),
    ("Utilities", "สาธารณูปโภค", 7),
)

COMPANY_COUNT = sum(count for _, _, count in SECTORS)
COMPANIES = tuple(f"DM{number:02d}" for number in range(1, COMPANY_COUNT + 1))
SECTOR_OF_COMPANY = tuple(
    number for number, (_, _, count) in enumerate(SECTORS) for _ in range(count)
)


def instruments() -> pd.DataFrame:
    rows = []
    symbols = iter(COMPANIES)
    for sector, sector_th, count in SECTORS:
        for number in range(1, count + 1):
            rows.append(
                _instrument(
                    next(symbols),
                    f"Demo {sector} {number:02d}",
                    f"เดโม {sector_th} {number:02d}",
                    "equity",
                    sector=sector,
                )
            )
    rows += [
        _instrument(INDEX, "Demo Index", "ดัชนีเดโม", "index"),
        _instrument(BOND, "Demo Bond Fund", "กองทุนพันธบัตรเดโม", "etf"),
        _instrument(GOLD, "Demo Gold Fund", "กองทุนทองเดโม", "etf"),
        _instrument(SILVER, "Demo Silver Fund", "กองทุนเงินเดโม", "etf"),
        _instrument(COIN, "Demo Coin", "เหรียญเดโม", "crypto", calendar="24/7", periods=365),
    ]
    return pd.DataFrame(rows)


def _instrument(
    symbol: str,
    name_en: str,
    name_th: str,
    asset_class: str,
    *,
    sector: str | None = None,
    calendar: str = "24/5",
    periods: int = 252,
) -> dict[str, Any]:
    return {
        "symbol": symbol,
        "provider_ids": {},
        "name_en": name_en,
        "name_th": name_th,
        "asset_class": asset_class,
        "market": MARKET,
        "currency": CURRENCY,
        "sector": sector,
        "calendar": calendar,
        "periods_per_year": periods,
        "lot_size": 1,
        "is_demo": True,
        "is_active": True,
        "sources": [SOURCE],
    }


def universes() -> pd.DataFrame:
    return pd.DataFrame([{"code": UNIVERSE, "name_en": "Demo companies", "name_th": "บริษัทเดโม"}])


def universe_members() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "universe_code": UNIVERSE,
            "symbol": COMPANIES,
            "valid_from": FIRST_DATE,
            "valid_to": pd.Series(pd.NaT, index=range(COMPANY_COUNT), dtype="datetime64[us]"),
        }
    )

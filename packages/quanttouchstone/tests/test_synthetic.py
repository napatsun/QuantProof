"""Demo market data (spec 03, section 10).

The checks recalculate every derived number from the published tables, without the helpers of
the package.
"""

import csv
import hashlib
import json
import math
import pathlib
import re
import socket
from dataclasses import fields

import numpy as np
import pandas as pd
import pytest
import quanttouchstone.synthetic
from quanttouchstone.sentiment import COMPONENTS, sentiment_score
from quanttouchstone.synthetic import COINTEGRATED_PAIRS, DemoData, build_demo_data
from quanttouchstone.synthetic._news import STORIES
from quanttouchstone.synthetic._random import STREAMS, stream

# SHA-256 of all tables for seed 42. A change here changes the demo that everyone sees: do it on
# purpose, never only to make the test pass on one machine.
EXPECTED_HASH = "bef39810e7e0bbc464249eebd60eb712f9669d55f2850c4a0ef1de3708c566f9"

COMPANIES = [f"DM{number:02d}" for number in range(1, 61)]
OTHERS = ["DMIDX", "DMBOND", "DMGOLD", "DMSILVER", "DMCOIN"]
LAST_DATE = pd.Timestamp("2026-12-18")
OTHER_SEEDS = [0, 1, 7, 2026]

# Columns of spec 04, with `symbol` for `instrument_id` and without `id`.
COLUMNS = {
    "instruments": "symbol provider_ids name_en name_th asset_class market currency sector "
    "calendar periods_per_year lot_size is_demo is_active sources",
    "universes": "code name_en name_th",
    "universe_members": "universe_code symbol valid_from valid_to",
    "prices_daily": "symbol date open high low close adj_close volume source quality_flag",
    "fundamentals": "symbol as_of shares_outstanding eps_ttm equity debt roe debt_to_equity source",
    "valuations_latest": "symbol as_of market_cap pe_ttm pb beta dividend_yield pays_dividend "
    "sources",
    "corporate_events": "symbol type event_date amount currency is_estimated source",
    "sentiment_daily": "is_demo kind date score components sources",
    "news_items": "is_demo url title publisher published_at summary symbols source",
}
MAY_BE_EMPTY = {
    ("instruments", "sector"),  # not a company
    ("universe_members", "valid_to"),  # still a member
    ("prices_daily", "volume"),  # DMIDX and DMBOND
    ("valuations_latest", "pe_ttm"),  # loss
    ("corporate_events", "amount"),  # earnings
    ("corporate_events", "currency"),  # earnings
}
KEYS = {
    "instruments": ["market", "symbol"],
    "universes": ["code"],
    "universe_members": ["universe_code", "symbol", "valid_from"],
    "prices_daily": ["symbol", "date"],
    "fundamentals": ["symbol", "as_of", "source"],
    "valuations_latest": ["symbol"],
    "corporate_events": ["symbol", "type", "event_date"],
    "sentiment_daily": ["is_demo", "kind", "date"],
    "news_items": ["url"],
}


@pytest.fixture(scope="module")
def demo() -> DemoData:
    return build_demo_data()


@pytest.fixture(scope="module", params=[42, *OTHER_SEEDS])
def any_demo(request: pytest.FixtureRequest) -> DemoData:
    return build_demo_data(request.param)


def table(data: DemoData, column: str) -> pd.DataFrame:
    """One price column of the 60 companies: a row for each day, a column for each symbol."""
    wide = data.prices_daily.pivot(index="date", columns="symbol", values=column)
    return wide[COMPANIES].dropna(how="all").astype("float64")


def bars(data: DemoData, symbol: str) -> pd.DataFrame:
    return data.prices_daily[data.prices_daily["symbol"] == symbol].set_index("date")


# ---------- The same data everywhere ----------


def _plain(value: object) -> object:
    """A form with no digits beyond the 10th, so that only a real change alters the hash."""
    if isinstance(value, dict):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_plain(item) for item in value]
    if isinstance(value, bool | np.bool_):
        return bool(value)
    if isinstance(value, int | np.integer):
        return int(value)
    if value is None or value is pd.NA or value is pd.NaT:
        return None
    if isinstance(value, float):
        return None if math.isnan(value) else f"{value:.10g}"
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    assert isinstance(value, str), type(value)
    return value


def data_hash(data: DemoData) -> str:
    digest = hashlib.sha256()
    for name in COLUMNS:
        frame: pd.DataFrame = getattr(data, name)
        digest.update(json.dumps([name, list(frame.columns)]).encode())
        for column in frame:
            values = [_plain(value) for value in frame[column].astype(object)]
            digest.update(json.dumps(values, ensure_ascii=False, sort_keys=True).encode())
    return digest.hexdigest()


def test_seed_42_has_the_same_hash_on_every_machine(demo: DemoData) -> None:
    assert data_hash(demo) == EXPECTED_HASH


def test_a_second_call_gives_the_same_data(demo: DemoData) -> None:
    again = build_demo_data(42)
    for field in fields(DemoData):
        first, second = getattr(demo, field.name), getattr(again, field.name)
        if isinstance(first, pd.Series):
            pd.testing.assert_series_equal(first, second)
        else:
            pd.testing.assert_frame_equal(first, second, check_exact=True)


def test_another_seed_gives_other_data(demo: DemoData) -> None:
    other = build_demo_data(43)
    changed = ["prices_daily", "fundamentals", "valuations_latest", "corporate_events"]
    for name in [*changed, "sentiment_daily"]:
        assert not getattr(demo, name).equals(getattr(other, name)), name
    for symbol in [*COMPANIES, *OTHERS]:
        assert bars(demo, symbol)["close"].iloc[-1] != bars(other, symbol)["close"].iloc[-1]
    for name in ["instruments", "universes", "universe_members", "news_items"]:
        pd.testing.assert_frame_equal(getattr(demo, name), getattr(other, name))


@pytest.mark.parametrize("seed", [-1, 1.5, True, "42"])
def test_a_bad_seed_is_an_error(seed: object) -> None:
    with pytest.raises((TypeError, ValueError), match="seed"):
        build_demo_data(seed)  # type: ignore[arg-type]


def test_streams_are_separate_and_keep_their_place() -> None:
    # Only add names at the end: another position is another stream, so other prices.
    assert STREAMS[:18] == (
        *("regime", "market", "sector", "company_traits", "company_noise", "pairs"),
        *("company_bars", "company_volume", "shares", "ratios", "dividends", "earnings"),
        *("bond", "metals", "metal_bars", "coin", "coin_bars", "crypto_sentiment"),
    )
    first = {name: stream(42, name).random() for name in STREAMS}
    assert len(set(first.values())) == len(STREAMS)
    # Other modules spawn from the same seed. They must not get the numbers behind the prices.
    spawned = [np.random.default_rng(s).random() for s in np.random.SeedSequence(42).spawn(50)]
    assert not set(first.values()) & {np.random.default_rng(42).random(), *spawned}


def test_uses_no_clock_no_network_and_no_global_random_state(
    demo: DemoData, monkeypatch: pytest.MonkeyPatch
) -> None:
    def forbidden(*_: object, **__: object) -> None:
        raise AssertionError("the network is not allowed here")

    monkeypatch.setattr(socket, "socket", forbidden)
    before = str(np.random.get_state())
    build_demo_data()
    assert str(np.random.get_state()) == before
    folder = pathlib.Path(quanttouchstone.synthetic.__file__).parent
    source = "".join(path.read_text(encoding="utf-8") for path in folder.glob("*.py"))
    assert not re.search(r"\b(now|today|utcnow|time\.time|open|read_csv)\(", source)


# ---------- The tables fit spec 04 ----------


def test_columns_and_empty_values(any_demo: DemoData) -> None:
    for name, columns in COLUMNS.items():
        frame = getattr(any_demo, name)
        assert list(frame.columns) == columns.split(), name
        assert len(frame) > 0
        assert not frame.duplicated(KEYS[name]).any(), name
        for column in frame:
            if (name, column) not in MAY_BE_EMPTY:
                assert frame[column].notna().all(), f"{name}.{column}"
        for column in frame.select_dtypes("float"):
            assert not np.isinf(frame[column]).any(), f"{name}.{column}"


def test_every_row_is_marked_as_demo(demo: DemoData) -> None:
    symbols = set(demo.instruments["symbol"])
    assert demo.instruments["is_demo"].all()
    assert (demo.instruments["market"] == "DEMO").all()
    assert demo.sentiment_daily["is_demo"].all()
    assert demo.news_items["is_demo"].all()
    for name in COLUMNS:
        frame = getattr(demo, name)
        if "symbol" in frame:
            assert set(frame["symbol"]) <= symbols, name
        if "source" in frame:
            assert (frame["source"] == "synthetic").all(), name
        if "sources" in frame:
            assert all(sources == ["synthetic"] for sources in frame["sources"]), name


def test_row_counts(demo: DemoData) -> None:
    counts = {name: len(getattr(demo, name)) for name in COLUMNS}
    assert counts["instruments"] == 65
    assert counts["universes"] == 1
    assert counts["universe_members"] == 60
    assert counts["prices_daily"] == 64 * 1512 + 2116
    assert counts["fundamentals"] == counts["valuations_latest"] == 60
    assert counts["news_items"] == 20


def test_instruments(demo: DemoData) -> None:
    rows = demo.instruments.set_index("symbol")
    assert list(rows.index) == COMPANIES + OTHERS
    companies = rows.loc[COMPANIES]
    assert (companies["asset_class"] == "equity").all()
    assert companies["sector"].nunique() == 8
    assert companies.groupby("sector").size().between(7, 8).all()
    assert rows.loc[OTHERS, "sector"].isna().all()
    assert rows.loc[OTHERS, "asset_class"].tolist() == ["index", "etf", "etf", "etf", "crypto"]
    coin = rows.index == "DMCOIN"
    assert (rows.loc[coin, ["calendar", "periods_per_year"]] == ["24/7", 365]).all(axis=None)
    assert (rows.loc[~coin, ["calendar", "periods_per_year"]] == ["24/5", 252]).all(axis=None)
    assert demo.universe_members["symbol"].tolist() == COMPANIES
    assert (demo.universe_members["universe_code"] == demo.universes["code"].item()).all()


def test_names_say_demo_and_are_not_real(demo: DemoData) -> None:
    rows = demo.instruments
    assert rows["name_en"].is_unique
    assert rows["name_th"].is_unique
    assert rows["name_en"].str.fullmatch(r"Demo [A-Z][A-Za-z ]+( \d\d)?").all()
    assert rows["name_th"].str.contains("เดโม").all()
    assert rows["name_en"].iloc[0] == "Demo Technology 01"
    real = _real_index_members()
    assert not set(rows["symbol"]) & {symbol for symbol, _ in real}
    assert not {name.lower() for name in rows["name_en"]} & {name.lower() for _, name in real}


def _real_index_members() -> list[tuple[str, str]]:
    folder = pathlib.Path(__file__).parents[3] / "data" / "reference"
    members = []
    for name in ("sp500.csv", "set50.csv"):
        with (folder / name).open(encoding="utf-8", newline="") as file:
            members += [(row["symbol"], row["name"]) for row in csv.DictReader(file)]
    assert len(members) > 500
    return members


# ---------- Prices ----------


def test_dates_are_fixed(demo: DemoData) -> None:
    weekdays = pd.bdate_range("2021-03-04", "2026-12-18")
    assert len(weekdays) == 1512
    for symbol in [*COMPANIES, *OTHERS[:-1]]:
        assert bars(demo, symbol).index.equals(weekdays), symbol
    every_day = pd.date_range("2021-03-04", "2026-12-18")
    assert bars(demo, "DMCOIN").index.equals(every_day)


def test_prices_are_possible(any_demo: DemoData) -> None:
    prices = any_demo.prices_daily
    assert (prices[["open", "high", "low", "close", "adj_close"]] > 0).all(axis=None)
    assert (prices["high"] >= prices[["open", "close"]].max(axis=1)).all()
    assert (prices["low"] <= prices[["open", "close"]].min(axis=1)).all()
    unadjusted = prices[["open", "high", "low", "close"]]
    pd.testing.assert_frame_equal(unadjusted, unadjusted.round(2))
    moves = prices.groupby("symbol")["close"].pct_change().abs()
    assert moves.max() < 0.5  # spec 03, section 3.4 flags a larger move
    assert (prices["quality_flag"] == 0).all()


def test_index_and_bond_have_closes_only(demo: DemoData) -> None:
    for symbol in ("DMIDX", "DMBOND"):
        rows = bars(demo, symbol)
        for column in ("open", "high", "low", "adj_close"):
            assert (rows[column] == rows["close"]).all()
        assert rows["volume"].isna().all()
    traded = demo.prices_daily[~demo.prices_daily["symbol"].isin(["DMIDX", "DMBOND"])]
    assert (traded["volume"] > 0).all()
    assert traded["volume"].dtype == "Int64"


def test_index_is_market_cap_with_constant_shares(any_demo: DemoData) -> None:
    close = table(any_demo, "close")
    shares = any_demo.fundamentals.set_index("symbol")["shares_outstanding"]
    index = bars(any_demo, "DMIDX")["close"]
    first = sum(close.iloc[0][symbol] * shares[symbol] for symbol in COMPANIES)
    for day in range(0, 1512, 27):
        value = sum(close.iloc[day][symbol] * shares[symbol] for symbol in COMPANIES)
        assert index.iloc[day] == pytest.approx(1000 * value / first, abs=0.0051)
    assert index.iloc[0] == 1000


def test_adjusted_close_from_the_events(any_demo: DemoData) -> None:
    events = any_demo.corporate_events
    paid = events[events["type"] == "ex_dividend"]
    for symbol in COMPANIES:
        rows = bars(any_demo, symbol)
        expected = rows["close"].copy()
        for event in paid[paid["symbol"] == symbol].itertuples():
            before = rows.index < event.event_date
            factor = 1 - event.amount / rows.loc[before, "close"].iloc[-1]
            expected[before] *= factor
        np.testing.assert_allclose(rows["adj_close"], expected, rtol=0, atol=1e-6)
        assert rows["adj_close"].iloc[-1] == rows["close"].iloc[-1]


def test_the_price_drops_by_the_dividend(demo: DemoData) -> None:
    """Over all dividends, the adjusted return on the ex-date is ordinary and the raw one lower."""
    adjusted = table(demo, "adj_close").pct_change()
    raw = table(demo, "close").pct_change()
    events = demo.corporate_events
    paid = events[events["type"] == "ex_dividend"]
    gap = [
        adjusted.at[e.event_date, e.symbol] - raw.at[e.event_date, e.symbol] for e in _rows(paid)
    ]
    before = table(demo, "close").shift(1)
    size = [e.amount / before.at[e.event_date, e.symbol] for e in _rows(paid)]
    np.testing.assert_allclose(gap, size, rtol=0.2)  # 1/(1-d) and the return of the day
    assert abs(np.mean([adjusted.at[e.event_date, e.symbol] for e in _rows(paid)])) < 0.004


def _rows(frame: pd.DataFrame) -> list:  # type: ignore[type-arg]
    return list(frame.itertuples())


def test_high_and_low_volatility_periods(any_demo: DemoData) -> None:
    returns = np.log(bars(any_demo, "DMIDX")["close"]).diff().dropna()
    turbulent = any_demo.high_volatility[returns.index]
    assert turbulent.mean() > 0.05
    assert (~turbulent).mean() > 0.3
    assert returns[turbulent].std() > 1.8 * returns[~turbulent].std()
    # And without looking at the hidden state: quiet and busy months differ far more than the
    # months of a market with one constant volatility (a ratio of about 1.7 at these quantiles).
    monthly = returns.rolling(21).std().dropna()
    assert monthly.quantile(0.95) > 2.2 * monthly.quantile(0.05)


def test_bond_does_not_follow_the_stocks(demo: DemoData) -> None:
    index = np.log(bars(demo, "DMIDX")["close"]).diff().dropna()
    bond = np.log(bars(demo, "DMBOND")["close"]).diff().dropna()
    assert abs(np.corrcoef(index, bond)[0, 1]) < 0.1
    assert bond.std() * math.sqrt(252) == pytest.approx(0.08, rel=0.1)


# ---------- The two cointegrated pairs (spec 06, section 5.2) ----------


def spread_statistics(y: np.ndarray, x: np.ndarray) -> tuple[float, float, float]:  # type: ignore[type-arg]
    """Hedge ratio, half-life and the t-value of b, by ordinary least squares."""
    log_y, log_x = np.log(y), np.log(x)
    beta = np.cov(log_y, log_x)[0, 1] / log_x.var(ddof=1)
    spread = log_y - log_y.mean() - beta * (log_x - log_x.mean())
    change, level = np.diff(spread), spread[:-1] - spread[:-1].mean()
    b = (level @ change) / (level @ level)
    residual = change - change.mean() - b * level
    error = math.sqrt(residual @ residual / (len(change) - 2) / (level @ level))
    assert -1 < b < 0
    return float(beta), -math.log(2) / math.log(1 + b), b / error


def test_pairs_share_a_sector_and_no_company(demo: DemoData) -> None:
    sector = demo.instruments.set_index("symbol")["sector"]
    assert len(COINTEGRATED_PAIRS) == 2
    assert len({symbol for pair in COINTEGRATED_PAIRS for symbol in pair}) == 4
    for y, x in COINTEGRATED_PAIRS:
        assert sector[y] == sector[x]


def test_pairs_pass_the_screen(any_demo: DemoData) -> None:
    prices = table(any_demo, "adj_close")
    returns = prices.pct_change().dropna()
    for y, x in COINTEGRATED_PAIRS:
        assert returns[y].corr(returns[x]) >= 0.70
        beta, half_life, t_value = spread_statistics(prices[y].to_numpy(), prices[x].to_numpy())
        assert beta > 0
        assert 2 <= half_life <= 60
        # Engle-Granger critical value at 1% for two series (MacKinnon 2010, constant, no trend).
        assert t_value < -3.90
        for start in range(0, 1512 - 504 + 1, 126):  # the formation windows of the Pair Lab
            window = prices.iloc[start : start + 504]
            assert window[y].pct_change().corr(window[x].pct_change()) >= 0.70
            beta, half_life, _ = spread_statistics(window[y].to_numpy(), window[x].to_numpy())
            assert beta > 0
            assert 2 <= half_life <= 60


# ---------- Ratios, dividends and dates ----------


def test_ratios_agree_with_prices_and_accounts(any_demo: DemoData) -> None:
    accounts = any_demo.fundamentals.set_index("symbol")
    values = any_demo.valuations_latest.set_index("symbol")
    events = any_demo.corporate_events
    index = bars(any_demo, "DMIDX")["close"].tolist()
    market = [index[t] / index[t - 1] - 1 for t in range(1512 - 252, 1512)]
    market_mean = sum(market) / 252
    for symbol in COMPANIES:
        rows = bars(any_demo, symbol)
        price = rows["close"].iloc[-1]
        account, value = accounts.loc[symbol], values.loc[symbol]
        shares = account["shares_outstanding"]
        assert value["as_of"] == LAST_DATE
        assert value["market_cap"] == pytest.approx(shares * price)
        assert value["pb"] == pytest.approx(price / (account["equity"] / shares))
        assert account["roe"] == pytest.approx(account["eps_ttm"] * shares / account["equity"])
        assert account["debt_to_equity"] == pytest.approx(account["debt"] / account["equity"])
        if account["eps_ttm"] > 0:
            assert value["pe_ttm"] == pytest.approx(price / account["eps_ttm"])
            assert value["pb"] == pytest.approx(value["pe_ttm"] * account["roe"])
        else:
            assert math.isnan(value["pe_ttm"])
            assert account["roe"] < 0

        paid = events[(events["symbol"] == symbol) & (events["type"] == "ex_dividend")]
        recent = paid[paid["event_date"] > pd.Timestamp("2025-12-18")]["amount"]
        assert value["dividend_yield"] == pytest.approx(recent.sum() / price)
        assert value["pays_dividend"] == (len(recent) > 0)

        adjusted = rows["adj_close"].tolist()
        stock = [adjusted[t] / adjusted[t - 1] - 1 for t in range(1512 - 252, 1512)]
        stock_mean = sum(stock) / 252
        above = sum(
            (s - stock_mean) * (m - market_mean) for s, m in zip(stock, market, strict=True)
        )
        below = sum((m - market_mean) ** 2 for m in market)
        assert value["beta"] == pytest.approx(above / below, abs=0.000051)


def test_fundamentals_do_not_use_a_later_date(demo: DemoData) -> None:
    assert (demo.fundamentals["as_of"] == pd.Timestamp("2026-09-30")).all()


def test_nine_losses_and_the_middle_of_the_ratios(any_demo: DemoData) -> None:
    accounts, values = any_demo.fundamentals, any_demo.valuations_latest
    assert (accounts["eps_ttm"] < 0).sum() == 9
    assert values["pe_ttm"].isna().sum() == 9
    assert (values["pe_ttm"].isna() == (accounts["eps_ttm"] < 0)).all()
    assert 12 < values["pe_ttm"].median() < 21  # lognormal with a median of 16
    assert (accounts[["shares_outstanding", "equity"]] > 0).all(axis=None)
    assert (accounts["debt"] >= 0).all()
    # The market is made of these companies, so their weighted beta is close to 1.
    weights = values["market_cap"] / values["market_cap"].sum()
    assert (weights * values["beta"]).sum() == pytest.approx(1, abs=0.1)


def test_36_companies_pay_twice_a_year(any_demo: DemoData) -> None:
    events = any_demo.corporate_events
    paid = events[events["type"] == "ex_dividend"]
    assert paid["symbol"].nunique() == 36
    assert any_demo.valuations_latest["pays_dividend"].sum() == 36
    assert any_demo.valuations_latest["dividend_yield"].max() < 0.12
    per_year = paid.groupby(["symbol", paid["event_date"].dt.year]).size().unstack()
    assert (per_year[[2022, 2023, 2024, 2025]] == 2).all(axis=None)
    recent = paid[paid["event_date"] > pd.Timestamp("2025-12-18")]
    assert (recent.groupby("symbol").size() == 2).all()
    assert paid["event_date"].between("2021-03-05", "2026-12-18").all()
    assert (paid["amount"] > 0).all()
    assert (paid["currency"] == "USD").all()
    losses = any_demo.valuations_latest.loc[any_demo.valuations_latest["pe_ttm"].isna(), "symbol"]
    assert not set(losses) & set(paid["symbol"])

    # Every ex-dividend day has one payment of the same amount, two to five weeks later.
    payments = events[events["type"] == "dividend_pay"]
    both = paid.reset_index(drop=True).join(payments.reset_index(drop=True), suffixes=("", "_pay"))
    assert len(payments) == len(paid)
    assert (both["symbol"] == both["symbol_pay"]).all()
    assert (both["amount"] == both["amount_pay"]).all()
    assert (both["event_date_pay"] - both["event_date"]).dt.days.between(14, 30).all()


def test_no_dividend_looks_missing(any_demo: DemoData) -> None:
    """The regular dates must not cause the DIVIDEND_GAP warning (spec 03, section 3.5)."""
    events = any_demo.corporate_events
    paid = events[events["type"] == "ex_dividend"]
    for _, dates in paid.groupby("symbol")["event_date"]:
        gaps = dates.diff().dt.days.dropna()
        limit = 1.7 * gaps.median()
        assert len(dates) >= 11
        assert gaps.max() <= limit
        assert (dates.iloc[0] - pd.Timestamp("2021-03-04")).days <= limit
        assert (LAST_DATE - dates.iloc[-1]).days <= limit


def test_earnings_every_quarter_with_estimates_ahead(any_demo: DemoData) -> None:
    events = any_demo.corporate_events
    assert (events["event_date"].dt.day_of_week < 5).all()
    earnings = events[events["type"] == "earnings"]
    assert (earnings.groupby("symbol").size() == 25).all()
    assert (earnings["is_estimated"] == (earnings["event_date"] > LAST_DATE)).all()
    assert (earnings.groupby("symbol")["is_estimated"].sum() == 2).all()
    assert earnings["amount"].isna().all()
    gaps = earnings.groupby("symbol")["event_date"].diff().dt.days.dropna()
    assert gaps.between(80, 105).all()
    assert not events.loc[events["type"] != "earnings", "is_estimated"].any()


# ---------- Sentiment ----------


def test_equity_sentiment_is_the_real_formula(demo: DemoData) -> None:
    expected = sentiment_score(
        bars(demo, "DMIDX")["close"], bars(demo, "DMBOND")["close"], table(demo, "close")
    )
    rows = demo.sentiment_daily[demo.sentiment_daily["kind"] == "qts_us"].set_index("date")
    expected = expected.dropna(subset=["score"])
    assert rows.index.equals(expected.index)
    assert len(rows) == 1512 - 320  # spec 06, section 8: 321 days before the first score
    assert rows.index[-1] == LAST_DATE
    np.testing.assert_array_equal(rows["score"], expected["score"])
    for name in [*COMPONENTS, "components_used", "breadth_stocks"]:
        stored = pd.Series([parts[name] for parts in rows["components"]], dtype="float64")
        np.testing.assert_array_equal(stored, expected[name].astype("float64"))
    assert rows["components"].iloc[0]["momentum"] is None  # needs 376 days
    assert rows["components"].iloc[-1]["components_used"] == 4
    json.dumps(rows["components"].tolist(), allow_nan=False)


def test_sentiment_is_from_0_to_100(any_demo: DemoData) -> None:
    scores = any_demo.sentiment_daily.groupby("kind")["score"]
    assert set(scores.groups) == {"qts_us", "crypto_fng"}
    assert (scores.min() >= 0).all()
    assert (scores.max() <= 100).all()
    assert (scores.max() - scores.min() > 50).all()  # not stuck in one band


def test_crypto_sentiment_returns_to_the_middle(any_demo: DemoData) -> None:
    rows = any_demo.sentiment_daily[any_demo.sentiment_daily["kind"] == "crypto_fng"]
    assert pd.DatetimeIndex(rows["date"]).equals(pd.date_range("2021-03-04", "2026-12-18"))
    score = rows["score"].to_numpy()
    assert (score == np.round(score)).all()
    assert np.corrcoef(score[:-1], np.diff(score))[0, 1] < -0.05
    assert 35 < score.mean() < 65


# ---------- News ----------


def test_news(demo: DemoData) -> None:
    news = demo.news_items
    assert len(news) == len(STORIES) == 20
    assert news["title"].is_unique
    assert news["url"].str.fullmatch(r"https://news\.demo\.invalid/\d\d").all()
    assert (news["publisher"] == "QuantTouchstone Demo News").all()
    end = pd.Timestamp("2026-12-19", tz="UTC")
    assert news["published_at"].between(end - pd.Timedelta(days=90), end).all()
    assert news["published_at"].is_monotonic_decreasing
    assert news["summary"].str.len().between(40, 500).all()
    symbols = set(demo.instruments["symbol"])
    names = demo.instruments.set_index("symbol")["name_en"]
    for story, row in zip(STORIES, news.itertuples(), strict=True):
        assert row.symbols
        assert set(row.symbols) <= symbols
        text = f"{row.title} {row.summary}"
        assert "{" not in text
        assert re.search(r"\b(Demo|[Ff]ictional)\b", text)  # nobody can mistake it for real news
        for symbol in re.findall(r"{(\w+)}", story.title + story.summary):
            assert symbol in row.symbols
            assert names[symbol] in text


def test_news_cannot_disagree_with_the_data_or_name_a_real_company(demo: DemoData) -> None:
    text = " ".join(demo.news_items["title"] + " " + demo.news_items["summary"])
    claims = r"[%$]|\b(shares|stock price|dividend|earnings|revenue|profits?|quarter|rose|fell)\b"
    assert not re.search(claims, text, re.IGNORECASE)
    for word in (
        "Reuters",
        "Bloomberg",
        "CNBC",
        "Federal Reserve",
        "FDA",
        "SEC",
        "OPEC",
        "Bitcoin",
    ):
        assert not re.search(rf"\b{word}\b", text), word
    ending = r",? (Inc|Corp|Corporation|Company|Co|Ltd|plc|Group|Holdings|PCL)\b.*$"
    words = {"target", "gap", "match", "block", "visa"}  # ordinary words are fine in lower case
    for _, name in _real_index_members():
        short = re.sub(ending, "", name).strip()
        if len(short) > 3 and short.lower() not in words:
            assert not re.search(rf"\b{re.escape(short)}\b", text), name

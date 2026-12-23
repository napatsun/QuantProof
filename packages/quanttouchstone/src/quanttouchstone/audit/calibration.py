"""Does the audit judge correctly? The proof on simulated markets (spec 12, section 4).

Three questions: how often does luck pass, how often is a real trend found, and is every strategy
that uses the future caught? The gates and their limits are those of the audit itself. Only the
limits for the calibration are here. Never change them, the markets or the seed to get a pass.
"""

import math
import time
from collections.abc import Callable, Iterable, Iterator, Mapping
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from functools import partial
from itertools import pairwise
from multiprocessing import get_context
from types import MappingProxyType
from typing import Any, Literal

import numpy as np
import pandas as pd

from quanttouchstone import provenance
from quanttouchstone.audit.gates import GATES, THRESHOLDS, VERDICTS, look_ahead_gate, verdict
from quanttouchstone.audit.look_ahead import Signals, _same, _values, look_ahead
from quanttouchstone.audit.simulated import (
    Mapper,
    Model,
    SimulatedAudits,
    continuous_rate,
    market_seeds,
    simulated_audits,
)
from quanttouchstone.backtest import Costs
from quanttouchstone.backtest.configs import Config, parameter_grid
from quanttouchstone.backtest.strategies import STRATEGIES
from quanttouchstone.backtest.validation import WARM_UP_DAYS, Market
from quanttouchstone.indicators._checks import Floats, whole_number
from quanttouchstone.metrics import _deviation
from quanttouchstone.montecarlo.markets import simulate_market

__all__ = [
    "BUILT_IN",
    "CHEATS",
    "FULL",
    "SCENARIOS",
    "Calibration",
    "Cheat",
    "Criterion",
    "LookAheadCheck",
    "Settings",
    "calibrate",
    "markdown",
    "process_mapper",
    "upper_bound",
]

# The limits of the calibration.
MAX_EVIDENCE = 0.05  # upper bound of the share of random markets with EVIDENCE_FOUND
MAX_LOW_P_VALUES = 0.08
MIN_DATA_PASSES = 0.8
MIN_STRONGEST = 0.25
CONFIDENCE = 0.95

RETURN_DAYS = 1_250
PERIODS = 252
DAILY_VOLATILITY = 0.01
RF = 0.02
COSTS = Costs(commission_bps=0, slippage_bps=5)
FAST = (5, 10, 15, 20, 25, 30, 40, 50)
SLOW = tuple(range(60, 201, 20))
CRASH = -0.025  # a daily return

# Name, model and the Sharpe ratio of someone who knows the trend.
SCENARIOS: Mapping[str, tuple[Model, float]] = MappingProxyType(
    {
        "gbm": ("gbm", 0.0),
        "regime": ("regime", 0.0),
        "trend_0.8": ("gbm", 0.8),
        "trend_1.6": ("gbm", 1.6),
        "trend_2.4": ("gbm", 2.4),
        "trend_3.2": ("gbm", 3.2),
    }
)
RANDOM = tuple(name for name, (_, sharpe) in SCENARIOS.items() if not sharpe)
TRENDS = tuple(name for name, (_, sharpe) in SCENARIOS.items() if sharpe)

BUILT_IN: Mapping[str, Mapping[str, Any]] = MappingProxyType(
    {
        "buy_hold": {},
        "sma_cross": {"fast": 20, "slow": 100},
        "ema_trend": {"n": 50},
        "rsi_reversion": {"low": 30, "exit": 55},
        "macd": {"fast": 12, "slow": 26, "signal": 9},
        "bollinger": {"n": 20, "k": 2.0},
        "donchian": {"n": 55, "m": 20},
        "random": {"hold": 10},
    }
)


@dataclass(frozen=True)
class Cheat:
    """A strategy that uses the price of tomorrow."""

    signals: Signals
    honest: Signals
    """The same strategy without the cheat, to find the markets where the cheat changes nothing."""


def _sma(fast: int, slow: int) -> Signals:
    return partial(STRATEGIES["sma_cross"].signals, params={"fast": fast, "slow": slow})


SLOW_SMA, FAST_SMA = _sma(20, 100), _sma(5, 20)  # those of spec 07, section 9.5


def _tomorrow(prices: pd.DataFrame) -> pd.Series:
    """The return of the next day, empty on the last day."""
    return prices["adj_close"].pct_change().shift(-1)


def _rises_tomorrow(prices: pd.DataFrame) -> pd.Series:
    return (_tomorrow(prices) > 0).astype(float)


def _rose_today(prices: pd.DataFrame) -> pd.Series:
    return (prices["adj_close"].pct_change() > 0).astype(float)


def _shifted(prices: pd.DataFrame) -> pd.Series:
    return SLOW_SMA(prices).shift(-1)


def _shifted_filled(prices: pd.DataFrame) -> pd.Series:
    return _shifted(prices).ffill()


def _keeps_winners(prices: pd.DataFrame) -> pd.Series:
    signal = FAST_SMA(prices)
    return signal.mask((signal == 0) & (signal.shift(1) == 1) & (_tomorrow(prices) > 0), 1.0)


def _avoids_crashes(prices: pd.DataFrame) -> pd.Series:
    signal = FAST_SMA(prices)
    return signal.mask((signal == 1) & (_tomorrow(prices) < CRASH), 0.0)


CHEATS: Mapping[str, Cheat] = MappingProxyType(
    {
        "close_of_tomorrow": Cheat(_rises_tomorrow, _rose_today),
        "shifted_sma": Cheat(_shifted, SLOW_SMA),
        "shifted_sma_filled": Cheat(_shifted_filled, SLOW_SMA),
        "sma_keeps_winners": Cheat(_keeps_winners, FAST_SMA),
        "sma_avoids_crashes": Cheat(_avoids_crashes, FAST_SMA),
    }
)


@dataclass(frozen=True)
class Settings:
    random_markets: int = 1_000
    """Of each random model."""
    trend_markets: int = 500
    """Of each strength."""
    look_ahead_markets: int = 200
    """Of each random model."""
    rounds: int = 1_000
    seed: int = 42

    def __post_init__(self) -> None:
        for name, value in asdict(self).items():
            whole_number(name, value, minimum=0 if name == "seed" else 1)


FULL = Settings()


@dataclass(frozen=True)
class LookAheadCheck:
    """One strategy on all the markets of the look-ahead part."""

    markets: int
    """Markets that count. For a cheat: those where it changes a signal on a checked day."""
    invalid: int
    """Those of them with the verdict INVALID."""


@dataclass(frozen=True)
class Criterion:
    name: str
    value: float | tuple[float, ...]
    rule: Literal["at_most", "at_least", "increasing"]
    limit: float | None
    passed: bool


@dataclass(frozen=True)
class Calibration:
    settings: Settings
    audits: dict[str, SimulatedAudits]
    """For each of `SCENARIOS`."""
    cheats: dict[str, LookAheadCheck]
    built_in: dict[str, LookAheadCheck]
    code_version: str
    processes: int = field(compare=False)
    seconds: dict[str, float] = field(compare=False)
    """Time for each part. It is no part of the result, so it is not compared."""

    @property
    def complete(self) -> bool:
        """False for a smaller run, which cannot replace the full one."""
        return self.settings == FULL

    @property
    def upper_bounds(self) -> dict[str, float]:
        """Of the share of EVIDENCE_FOUND."""
        return {
            name: upper_bound(
                round(audits.verdicts["EVIDENCE_FOUND"] * audits.markets), audits.markets
            )
            for name, audits in self.audits.items()
        }

    @property
    def low_p_values(self) -> float:
        """Share of all random markets where the p-value of the best config passes G5."""
        both = [self.audits[name] for name in RANDOM]
        passed = sum(audits.pass_rates["G5_PERMUTATION"] * audits.markets for audits in both)
        return passed / sum(audits.markets for audits in both)

    @property
    def criteria(self) -> tuple[Criterion, ...]:
        """Every criterion of spec 12, section 4."""
        bounds = self.upper_bounds
        found = [self.audits[name].verdicts["EVIDENCE_FOUND"] for name in TRENDS]
        return (
            *(_at_most(f"evidence_{name}", bounds[name], MAX_EVIDENCE) for name in RANDOM),
            _at_most("p_value", self.low_p_values, MAX_LOW_P_VALUES),
            *(
                _at_least(f"data_{name}", self.audits[name].pass_rates["G1_DATA"], MIN_DATA_PASSES)
                for name in RANDOM
            ),
            Criterion(
                "trend_increasing",
                tuple(found),
                "increasing",
                None,
                all(weak < strong for weak, strong in pairwise(found)),
            ),
            _at_least("trend_strongest", found[-1], MIN_STRONGEST),
            # Without a market to judge nothing is proved, so that is a failure too.
            *(
                _at_least(f"cheat_{name}", _share(check.invalid, check.markets), 1)
                for name, check in self.cheats.items()
            ),
            *(
                _at_least(
                    f"built_in_{name}", _share(check.markets - check.invalid, check.markets), 1
                )
                for name, check in self.built_in.items()
            ),
        )

    @property
    def passed(self) -> bool:
        return all(criterion.passed for criterion in self.criteria)

    def as_dict(self) -> dict[str, Any]:
        """For JSON. Everything comes from simulated markets, so it may be published."""
        return {
            "passed": self.passed,
            "complete": self.complete,
            "criteria": [asdict(criterion) for criterion in self.criteria],
            "upper_bounds": self.upper_bounds,
            "low_p_values": self.low_p_values,
            "thresholds": {
                gate: dict(limit) if isinstance(limit, dict) else limit
                for gate, limit in THRESHOLDS.items()
            },
            **asdict(self),
        }


def _at_most(name: str, value: float, limit: float) -> Criterion:
    return Criterion(name, value, "at_most", limit, value <= limit)


def _at_least(name: str, value: float, limit: float) -> Criterion:
    return Criterion(name, value, "at_least", limit, value >= limit)


def _share(part: int, total: int) -> float:
    return part / total if total else 0.0


def upper_bound(found: int, total: int, confidence: float = CONFIDENCE) -> float:
    """One-sided Clopper-Pearson: the highest rate that still explains so few as `found`.

    At that rate, `found` or fewer out of `total` have the probability 1 - `confidence`.
    """
    total = whole_number("total", total, minimum=1)
    found = whole_number("found", found, minimum=0)
    if found > total:
        raise ValueError(f"found must be at most total, got {found} of {total}")
    if found == total:
        return 1.0
    ways = [
        math.lgamma(total + 1) - math.lgamma(k + 1) - math.lgamma(total - k + 1)
        for k in range(found + 1)
    ]
    low, high = found / total, 1.0
    while low < (rate := (low + high) / 2) < high:
        yes, no = math.log(rate), math.log1p(-rate)
        chance = math.fsum(math.exp(w + k * yes + (total - k) * no) for k, w in enumerate(ways))
        if chance > 1 - confidence:
            low = rate
        else:
            high = rate
    return high


@contextmanager
def process_mapper(processes: int) -> Iterator[Mapper]:
    """A `map` that keeps the order and uses `processes` processes. 1 stays in this process."""
    if whole_number("processes", processes, minimum=1) == 1:
        yield map
        return
    # `spawn` works the same on every system and copies no threads.
    with ProcessPoolExecutor(processes, mp_context=get_context("spawn")) as pool:
        yield partial(pool.map, chunksize=2)


def calibrate(
    settings: Settings = FULL,
    *,
    processes: int = 1,
    progress: Callable[[str], None] = lambda line: None,
) -> Calibration:
    """Run every part of spec 12, section 4. The result does not depend on `processes`."""
    seconds: dict[str, float] = {}

    def timed[T](name: str, work: Callable[[], T]) -> T:
        start = time.perf_counter()
        result = work()
        seconds[name] = time.perf_counter() - start
        progress(f"{name}: {seconds[name]:.0f} s")
        return result

    with process_mapper(processes) as mapper:
        audits = {
            name: timed(name, partial(scenario, name, settings, mapper=mapper))
            for name in SCENARIOS
        }
        cheats, built_in = timed("look_ahead", partial(_look_ahead_checks, settings, mapper))
    return Calibration(
        settings=settings,
        audits=audits,
        cheats=cheats,
        built_in=built_in,
        code_version=provenance.CODE_VERSION,
        processes=processes,
        seconds=seconds,
    )


def scenario(name: str, settings: Settings, *, mapper: Mapper = map) -> SimulatedAudits:
    """Audit the best of the 64 configs on every market of one of `SCENARIOS`."""
    model, sharpe = SCENARIOS[name]
    market = _reference()
    days = market.prices.index
    grid = parameter_grid(
        "sma_cross", {"fast": FAST[0], "slow": SLOW[0]}, {"fast": FAST, "slow": SLOW}
    )
    family = [
        Config(
            strategy="sma_cross",
            params=params,
            instrument_ids=(market.instrument_id,),
            start=days[WARM_UP_DAYS],
            end=days[-1],
            costs=COSTS,
            rf=RF,
        )
        for params in grid.params
    ]
    return simulated_audits(
        family[0],
        family,
        market,
        model=model,
        trend_sharpe=sharpe,
        markets=settings.trend_markets if sharpe else settings.random_markets,
        seed=settings.seed,
        rounds=settings.rounds,
        cuts="all",
        mapper=mapper,
    )


def _reference() -> Market:
    """Prices with exactly the days and the volatility that `simulated_audits` has to copy."""
    steps = np.resize([1.0, -1.0], RETURN_DAYS)
    steps *= DAILY_VOLATILITY / float(_deviation(steps))
    closes = 100 * np.exp(np.concatenate((np.zeros(WARM_UP_DAYS + 1), np.cumsum(steps))))
    prices = pd.DataFrame(
        dict.fromkeys(("open", "high", "low", "close", "adj_close"), closes),
        index=pd.bdate_range("2000-01-03", periods=len(closes)),
    )
    return Market(1, "SIM", "USD", PERIODS, prices)


def _look_ahead_checks(
    settings: Settings, mapper: Mapper
) -> tuple[dict[str, LookAheadCheck], dict[str, LookAheadCheck]]:
    """G2 of every cheat and of every built-in strategy on the first random markets."""
    seeds = market_seeds(settings.seed, settings.look_ahead_markets)
    tasks = [(SCENARIOS[name][0], number) for name in RANDOM for number in seeds]
    results = list(mapper(_check_market, tasks))

    def total(part: int, name: str) -> LookAheadCheck:
        outcomes = [result[part][name] for result in results]
        counted = [invalid for invalid in outcomes if invalid is not None]
        return LookAheadCheck(markets=len(counted), invalid=sum(counted))

    return {name: total(0, name) for name in CHEATS}, {name: total(1, name) for name in BUILT_IN}


def _check_market(
    task: tuple[Model, int],
) -> tuple[dict[str, bool | None], dict[str, bool | None]]:
    """Whether each strategy is INVALID. None if the cheat changes no signal of this market."""
    model, number = task
    prices = simulate_market(
        model,
        days=WARM_UP_DAYS + 1 + RETURN_DAYS,
        volatility=DAILY_VOLATILITY * PERIODS**0.5,
        mean_return=continuous_rate(RF),
        periods_per_year=PERIODS,
        seed=number,
    )
    cheats = {
        name: _invalid(cheat.signals, prices) if _differs(cheat, prices) else None
        for name, cheat in CHEATS.items()
    }
    built_in: dict[str, bool | None] = {
        code: _invalid(partial(STRATEGIES[code].signals, params=params, seed=number), prices)
        for code, params in BUILT_IN.items()
    }
    return cheats, built_in


def _differs(cheat: Cheat, prices: pd.DataFrame) -> bool:
    """On a day after the warm-up and before the last one."""
    signals, honest = (_checked_days(way, prices) for way in (cheat.signals, cheat.honest))
    return not _same(signals, honest).all()


def _checked_days(signals: Signals, prices: pd.DataFrame) -> Floats:
    return _values(signals, prices)[WARM_UP_DAYS:-1]


def _invalid(signals: Signals, prices: pd.DataFrame) -> bool:
    gate = look_ahead_gate(look_ahead(signals, prices, warm_up_days=WARM_UP_DAYS, cuts="all"))
    return gate.status == "fail" and verdict([gate]) == "INVALID"


RULES = {"at_most": "≤", "at_least": "≥", "increasing": "เพิ่มทุกระดับ"}
MARKET_NAMES = {
    "gbm": "สุ่ม GBM",
    "regime": "สุ่ม regime",
    **{name: f"แนวโน้ม S = {SCENARIOS[name][1]}" for name in TRENDS},
}


def markdown(result: Calibration) -> str:
    """The report for people, in Thai like the specs."""
    settings = result.settings
    minutes = sum(result.seconds.values()) / 60
    lines = [
        "# ผล calibration ของ Audit",
        "",
        f"**ผลรวม: {_outcome(result.passed)}**",
        "",
    ]
    if not result.complete:
        lines += ["> **แบบย่อ ใช้แทนชุดเต็มไม่ได้** จำนวนตลาด จำนวนรอบ หรือ seed ไม่ตรงกับ spec 12 ข้อ 4", ""]
    lines += [
        "ข้อมูลจำลองทั้งหมด ไม่มีราคาจริง วิธีและเกณฑ์อยู่ใน spec 12 ข้อ 4",
        "",
        f"- `code_version`: `{result.code_version}`",
        f"- seed: {settings.seed}",
        f"- permutation: {settings.rounds:,} รอบ, `g2_cuts = all`",
        f"- เวลา: {minutes:.1f} นาที ด้วย {result.processes} process",
        "",
        "## เกณฑ์",
        "",
        *_table(
            ("เกณฑ์", "ค่าที่ได้", "ต้องได้", "ผล"),
            [
                (f"`{c.name}`", _value(c.value), _needed(c), _outcome(c.passed))
                for c in result.criteria
            ],
        ),
        "",
        "`evidence_*` คือขอบบน 95% ของอัตรา `EVIDENCE_FOUND`",
        "",
        "## อัตราผ่านทุกด่าน",
        "",
        *_table(
            ("ตลาด", "จำนวน", *(gate[:2] for gate in GATES), "`EVIDENCE_FOUND`", "ขอบบน 95%"),
            [
                (
                    MARKET_NAMES[name],
                    f"{audits.markets:,}",
                    *(
                        "ข้อมูล" if gate == "G4_PBO" else _value(audits.pass_rates[gate])
                        for gate in GATES
                    ),
                    _value(audits.verdicts["EVIDENCE_FOUND"]),
                    f"{result.upper_bounds[name]:.2%}",
                )
                for name, audits in result.audits.items()
            ],
        ),
        "",
        f"p ≤ 0.05 ในตลาดสุ่มรวมทั้งสองแบบ: {_value(result.low_p_values)} แยกแต่ละแบบอยู่ในช่อง G5",
        "",
        "## สัดส่วนทุกคำตัดสิน",
        "",
        *_table(
            ("ตลาด", *(f"`{name}`" for name in VERDICTS)),
            [
                (MARKET_NAMES[name], *(_value(audits.verdicts[v]) for v in VERDICTS))
                for name, audits in result.audits.items()
            ],
        ),
        "",
        "## จับ look-ahead",
        "",
        f"ตลาดสุ่ม GBM {settings.look_ahead_markets:,} ชุดและ regime "
        f"{settings.look_ahead_markets:,} ชุด นับกลยุทธ์โกงเฉพาะตลาดที่การโกงเปลี่ยนสัญญาณ",
        "",
        *_table(
            ("กลยุทธ์", "โกง", "ตลาดที่นับ", "ได้ `INVALID`"),
            [
                (f"`{name}`", kind, f"{check.markets:,}", f"{check.invalid:,}")
                for kind, checks in (("ใช่", result.cheats), ("ไม่", result.built_in))
                for name, check in checks.items()
            ],
        ),
    ]
    return "\n".join(lines) + "\n"


def _table(head: Iterable[str], rows: Iterable[Iterable[str]]) -> list[str]:
    names = list(head)
    return [f"| {' | '.join(row)} |" for row in (names, ["---"] * len(names), *rows)]


def _outcome(passed: bool) -> str:
    return "ผ่าน" if passed else "ไม่ผ่าน"


def _value(value: float | tuple[float, ...]) -> str:
    return " → ".join(f"{x:.2%}" for x in (value if isinstance(value, tuple) else (value,)))


def _needed(criterion: Criterion) -> str:
    rule = RULES[criterion.rule]
    return rule if criterion.limit is None else f"{rule} {criterion.limit:.0%}"

"""Is the Sharpe ratio better than the best of many lucky tries? (spec 07, sections 7 and 9.3)

Sharpe ratios are per period, unless a name or a docstring says per year. Kurtosis is 3 for a
normal distribution. Whether the gate G3 passes is decided elsewhere.
"""

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from statistics import NormalDist
from typing import Literal

import numpy as np
import pandas as pd

from quanttouchstone.backtest.configs import Config
from quanttouchstone.backtest.trials import TrialLedger, current_trials, n_trials
from quanttouchstone.backtest.validation import Market, evaluate
from quanttouchstone.indicators._checks import Floats, finite_values, whole_number
from quanttouchstone.metrics import MIN_RETURNS, ROUNDING, _deviation, _sharpe_ratios

__all__ = [
    "REQUIRED_DSR",
    "DeflatedSharpe",
    "deflated_sharpe",
    "expected_best_sharpe",
    "family_deflated_sharpe",
    "probabilistic_sharpe",
    "sharpe_required",
]

REQUIRED_DSR = 0.95
EULER_GAMMA = 0.5772156649
MAX_SHARPE = 1e6  # per period: the search for `sharpe_required` ends here
NORMAL = NormalDist()

type Reason = Literal["TOO_FEW_RETURNS", "ZERO_DEVIATION", "NO_STANDARD_ERROR"]


@dataclass(frozen=True)
class DeflatedSharpe:
    dsr: float | None
    reason: Reason | None
    """Why there is no DSR: under 60 returns, returns that do not vary, or a term under the root
    that is not above 0."""
    sharpe: float | None
    """Per year, of the run."""
    sharpe_required: float | None
    """Per year: the Sharpe ratio with a DSR of 0.95 if all else stays the same."""
    expected_best: float | None
    """SR0 per year: the best Sharpe ratio to expect from N tries without any skill."""
    n_trials: int
    """N, with the trials outside the system."""
    trials_without_sharpe: int
    """Part of N that adds nothing to the variance."""
    variance: float | None
    """V: of the Sharpe ratios per period."""
    variance_source: Literal["trials", "one_over_t"] | None
    """1/T stands in if fewer than 2 trials have a Sharpe ratio, or if all are equal."""
    n_obs: int
    skewness: float | None
    kurtosis: float | None
    warnings: tuple[Literal["EXTERNAL_TRIALS_WITHOUT_SHARPE"], ...]


def probabilistic_sharpe(
    sharpe: float, benchmark: float, *, n_obs: int, skewness: float, kurtosis: float
) -> float | None:
    """PSR: the probability that the true Sharpe ratio is above `benchmark`.

    None if the term under the root is not above 0.
    """
    score = _score(sharpe, benchmark, n_obs, skewness, kurtosis)
    return None if score is None else NORMAL.cdf(score)


def expected_best_sharpe(variance: float, trials: int) -> float:
    """SR0: the best Sharpe ratio to expect from `trials` tries without any skill."""
    trials = whole_number("trials", trials, minimum=1)
    if not (math.isfinite(variance) and variance >= 0):
        raise ValueError(f"variance must be a finite number of at least 0, got {variance!r}")
    if trials == 1:
        return 0.0
    # -inv_cdf(p) is inv_cdf(1 - p), without the digits that 1 - p loses for many trials.
    typical = -NORMAL.inv_cdf(1 / trials)
    extreme = -NORMAL.inv_cdf(1 / (trials * math.e))
    return math.sqrt(variance) * ((1 - EULER_GAMMA) * typical + EULER_GAMMA * extreme)


def sharpe_required(
    benchmark: float,
    *,
    n_obs: int,
    skewness: float,
    kurtosis: float,
    probability: float = REQUIRED_DSR,
) -> float | None:
    """The lowest Sharpe ratio whose PSR against `benchmark` is `probability`, by bisection.

    With `expected_best_sharpe` as the benchmark this is the Sharpe ratio that the DSR asks for.
    None if no Sharpe ratio is enough, which needs a kurtosis too high for `n_obs` returns.
    """
    if not (math.isfinite(benchmark) and benchmark >= 0):
        raise ValueError(f"benchmark must be a finite number of at least 0, got {benchmark!r}")
    if not 0.5 < probability < 1:
        raise ValueError(f"probability must be between 0.5 and 1, got {probability!r}")
    if kurtosis < skewness**2 + 1 - 1e-9:
        raise ValueError("no distribution has a kurtosis below skewness**2 + 1")
    target = NORMAL.inv_cdf(probability)

    def enough(sharpe: float) -> bool:
        score = _score(sharpe, benchmark, n_obs, skewness, kurtosis)
        return score is None or score >= target  # None: the score has no upper limit here

    # The slope of the score has the sign of `start + sharpe * change`. It is positive at the
    # benchmark, so the score either rises for ever or up to one peak.
    start = 1 - skewness * benchmark / 2
    change = (kurtosis - 1) / 4 * benchmark - skewness / 2
    peak = -start / change if change < 0 else math.inf
    limit = max(min(peak, MAX_SHARPE), benchmark)
    low, high = benchmark, min(benchmark + 1, limit)
    while not enough(high) and high < limit:
        high = min(2 * high, limit)
    if not enough(high):
        return None
    while low < (middle := (low + high) / 2) < high:
        if enough(middle):
            high = middle
        else:
            low = middle
    return high


def deflated_sharpe(
    excess_returns: pd.Series,
    trial_sharpes: Sequence[float | None],
    *,
    n_trials: int,
    periods_per_year: int,
) -> DeflatedSharpe:
    """The DSR of a run with these excess returns, chosen from `n_trials` configs.

    `trial_sharpes` has the Sharpe ratio per period of every trial that the system knows, the run
    included, and None for a trial without one. The rest of `n_trials` was tried elsewhere.
    """
    periods = whole_number("periods_per_year", periods_per_year, minimum=1)
    trials = whole_number("n_trials", n_trials, minimum=max(1, len(trial_sharpes)))
    values = finite_values("excess_returns", excess_returns)
    known = np.array([ratio for ratio in trial_sharpes if ratio is not None], dtype=np.float64)
    if not np.isfinite(known).all():
        raise ValueError("trial_sharpes must be finite numbers or None")

    n_obs = len(values)
    reason: Reason | None = None
    ratio = math.nan
    if n_obs < MIN_RETURNS:
        reason = "TOO_FEW_RETURNS"
    elif math.isnan(ratio := float(_sharpe_ratios(values))):
        reason = "ZERO_DEVIATION"

    dsr = required = best = variance = skewness = kurtosis = None
    source: Literal["trials", "one_over_t"] | None = None
    if reason is None:
        variance, source = _variance(known, n_obs)
        best = expected_best_sharpe(variance, trials)
        skewness, kurtosis = _shape(values)
        dsr = probabilistic_sharpe(ratio, best, n_obs=n_obs, skewness=skewness, kurtosis=kurtosis)
        if dsr is None:
            reason = "NO_STANDARD_ERROR"
        else:
            required = sharpe_required(best, n_obs=n_obs, skewness=skewness, kurtosis=kurtosis)

    scale = periods**0.5
    return DeflatedSharpe(
        dsr=dsr,
        reason=reason,
        sharpe=None if math.isnan(ratio) else ratio * scale,
        sharpe_required=None if required is None else required * scale,
        expected_best=None if best is None else best * scale,
        n_trials=trials,
        trials_without_sharpe=trials - len(known),
        variance=variance,
        variance_source=source,
        n_obs=n_obs,
        skewness=skewness,
        kurtosis=kurtosis,
        warnings=("EXTERNAL_TRIALS_WITHOUT_SHARPE",) if trials > len(trial_sharpes) else (),
    )


def family_deflated_sharpe(
    config: Config, ledger: TrialLedger, markets: Mapping[int, Market]
) -> DeflatedSharpe:
    """The DSR of the run of `config`, against every trial of its family.

    `markets` has every instrument of the family. A trial without a row for the data and the code
    of now is computed and its row added, as in `current_trials`. N stays the same.
    """
    if config.config_hash not in {member.config_hash for member in ledger.configs()}:
        raise ValueError("the family must contain the config")
    (instrument_id,) = config.instrument_ids
    market = markets[instrument_id]
    trials = current_trials(ledger, markets)
    return deflated_sharpe(
        evaluate(config, market).backtest.excess_returns,
        [trial.sharpe_per_period for trial in trials],
        n_trials=n_trials(ledger),
        periods_per_year=market.periods_per_year,
    )


def _score(
    sharpe: float, benchmark: float, n_obs: int, skewness: float, kurtosis: float
) -> float | None:
    """The number of standard errors between the two Sharpe ratios."""
    n_obs = whole_number("n_obs", n_obs, minimum=2)
    under_root = 1 - skewness * sharpe + (kurtosis - 1) / 4 * sharpe**2
    if under_root <= ROUNDING:
        return None
    return (sharpe - benchmark) * math.sqrt(n_obs - 1) / math.sqrt(under_root)


def _variance(sharpes: Floats, n_obs: int) -> tuple[float, Literal["trials", "one_over_t"]]:
    if len(sharpes) >= 2 and (deviation := float(_deviation(sharpes))) > 0:
        return deviation**2, "trials"
    return 1 / n_obs, "one_over_t"


def _shape(values: Floats) -> tuple[float, float]:
    """Skewness and kurtosis from moments that divide by n."""
    moved = values - values.mean()
    moved /= np.sqrt(np.mean(moved**2))
    return float(np.mean(moved**3)), float(np.mean(moved**4))

"""Does choosing the best config help on other days? PBO by CSCV (spec 07, section 8).

The days are cut into blocks. Each half of the blocks chooses the config with the best Sharpe
ratio, and the other half shows how that config ranks there. PBO is for information only.
"""

import itertools
import math
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Literal

import numpy as np
import numpy.typing as npt
import pandas as pd

from quanttouchstone.backtest.configs import Config, comparison_group
from quanttouchstone.backtest.validation import Market, evaluate
from quanttouchstone.indicators._checks import Floats, finite_values
from quanttouchstone.metrics import MIN_RETURNS, ROUNDING, _deviation
from quanttouchstone.montecarlo._distribution import Distribution, distribution

__all__ = ["MIN_CONFIGS", "Overfitting", "cscv", "group_overfitting"]

BLOCKS = (10, 16)  # spec 02, section 6: 10 for `hosted`, 16 for `local`
MIN_CONFIGS = 10
CHUNK = 64  # splits at a time, which keeps 1,000 configs within some megabytes


@dataclass(frozen=True)
class Overfitting:
    status: Literal["info", "not_applicable", "skipped"]
    """`skipped` means too little data. See spec 07, section 9.2."""
    reason: Literal["TOO_FEW_CONFIGS", "TOO_FEW_DAYS", "NO_SPLITS"] | None
    """Why there is no PBO: under 10 configs, under 60 days in half of the blocks, or no split
    with a config to choose."""
    pbo: float | None
    """Share of the splits in which the chosen config is not above the middle of the others."""
    logit: Distribution | None
    """Lambda over the splits. Below 0 the chosen config is in the lower half."""
    configs: int
    """N: the configs that were used."""
    flat_configs: int
    """Left out: their returns do not vary on any of the days used."""
    splits: int
    """Splits that were used. 0 without a PBO."""
    skipped_splits: int
    """Left out: no config has returns that vary in the half that chooses."""
    blocks: int
    days: int
    """Days that were used."""
    dropped_days: int
    """The oldest days, left out so that all blocks are equally long."""


def cscv(excess_returns: pd.DataFrame, *, blocks: int = 10) -> Overfitting:
    """PBO of configs with one column of excess returns each, all on the same days.

    Equal Sharpe ratios: the first column is chosen, and they share their average rank.
    """
    if blocks not in BLOCKS:
        raise ValueError(f"blocks must be one of {BLOCKS}, got {blocks!r}")
    if not isinstance(excess_returns, pd.DataFrame):
        raise TypeError(
            f"excess_returns must be a pandas DataFrame, got {type(excess_returns).__name__}"
        )
    values = np.empty(excess_returns.shape)
    for number, (name, column) in enumerate(excess_returns.items()):
        values[:, number] = finite_values(f"excess_returns[{name!r}]", column)

    size, dropped_days = divmod(len(values), blocks)
    values = values[dropped_days:]
    # Without a full block no day is left, so no config is known to be flat.
    varies = _deviation(values.T) > 0 if size else np.ones(values.shape[1], dtype=np.bool_)
    configs = int(varies.sum())

    status: Literal["info", "not_applicable", "skipped"] = "info"
    reason: Literal["TOO_FEW_CONFIGS", "TOO_FEW_DAYS", "NO_SPLITS"] | None = None
    logits = np.empty(0)
    skipped_splits = 0
    if configs < MIN_CONFIGS:
        status, reason = "not_applicable", "TOO_FEW_CONFIGS"
    elif size * blocks // 2 < MIN_RETURNS:
        status, reason = "skipped", "TOO_FEW_DAYS"
    else:
        logits = _logits(values[:, varies], blocks)
        skipped_splits = math.comb(blocks, blocks // 2) - len(logits)
        if not len(logits):
            status, reason = "skipped", "NO_SPLITS"
    return Overfitting(
        status=status,
        reason=reason,
        pbo=float(np.mean(logits <= 0)) if len(logits) else None,
        logit=distribution(logits) if len(logits) else None,
        configs=configs,
        flat_configs=len(varies) - configs,
        splits=len(logits),
        skipped_splits=skipped_splits,
        blocks=blocks,
        days=len(values),
        dropped_days=dropped_days,
    )


def group_overfitting(
    config: Config, family: Iterable[Config], market: Market, *, blocks: int = 10
) -> Overfitting:
    """PBO of the comparison group of `config`, which `family` must contain."""
    group = comparison_group(config, family)
    if config.config_hash not in {member.config_hash for member in group}:
        raise ValueError("family must contain the config")
    returns = [evaluate(member, market).backtest.excess_returns for member in group]
    return cscv(pd.concat(returns, axis=1, keys=range(len(group))), blocks=blocks)


def _logits(values: Floats, blocks: int) -> Floats:
    """Lambda of each split that has a config to choose."""
    parts = values.reshape(blocks, -1, values.shape[1])
    means = parts.mean(axis=1)
    squares = ((parts - means[:, np.newaxis]) ** 2).sum(axis=1)
    splits = np.array(list(itertools.combinations(range(blocks), blocks // 2)))
    # In this order the last row has the blocks that the first one leaves out, and so on.
    pairs = len(splits) // 2
    halves, others = splits[:pairs], splits[::-1][:pairs]

    found = []
    for start in range(0, pairs, CHUNK):
        part = slice(start, start + CHUNK)
        one = _ratios(means, squares, parts.shape[1], halves[part])
        two = _ratios(means, squares, parts.shape[1], others[part])
        found += [_ranked(one, two), _ranked(two, one)]
    return np.concatenate(found)


def _ratios(means: Floats, squares: Floats, size: int, chosen: npt.NDArray[np.int64]) -> Floats:
    """Sharpe ratio of each config on the chosen blocks, one row for each split. NaN if flat.

    `squares` are sums around the mean of each block. Adding the distances between these means
    loses no digits where the returns hardly vary. Equal columns give exactly equal ratios.
    """
    block_means = means[chosen]
    mean = block_means.mean(axis=1)
    apart = ((block_means - mean[:, np.newaxis]) ** 2).sum(axis=1)
    days = size * chosen.shape[1]
    deviation = np.sqrt((squares[chosen].sum(axis=1) + size * apart) / (days - 1))
    ratios = np.full(mean.shape, np.nan)
    np.divide(mean, deviation, out=ratios, where=deviation > ROUNDING)
    return ratios


def _ranked(inside: Floats, outside: Floats) -> Floats:
    """Lambda of the best config of `inside` by its rank in `outside`. The worst has rank 1."""
    usable = ~np.isnan(inside).all(axis=1)
    inside, outside = inside[usable], np.nan_to_num(outside[usable], nan=0.0)
    best = np.where(np.isnan(inside), -np.inf, inside).argmax(axis=1)
    own = outside[np.arange(len(best)), best][:, np.newaxis]
    rank = (outside < own).sum(axis=1) + ((outside == own).sum(axis=1) + 1) / 2
    logits: Floats = np.log(rank / (inside.shape[1] + 1 - rank))  # omega / (1 - omega)
    return logits

"""Monte Carlo methods (spec 07, section 6).

This file has only the sampler, because `quanttouchstone.metrics` uses it. The methods need the
metrics and the backtest, so import them from their own modules: `analysis` (block bootstrap),
`permutation`, `stress` (costs and delay), `markets` (simulated markets) and `prices` (possible
future prices). The import rules in pyproject.toml keep it that way.
"""

from quanttouchstone.montecarlo._bootstrap import mean_block_length, stationary_bootstrap

__all__ = ["mean_block_length", "stationary_bootstrap"]

"""One random stream for each Monte Carlo method (spec 07, section 11)."""

import numpy as np

# Keeps these streams apart from those of any other module that is given the same seed.
MODULE_KEY = int.from_bytes(b"mont")

# The position of a name selects its stream. Add new names at the end, never reorder or remove one.
STREAMS = (
    "bootstrap",
    "permutation",
    "cost_stress",
    "gbm_market",
    "regime_market",
    "price_gbm",
    "trend_market",
)


def stream(seed: int, name: str) -> np.random.Generator:
    key = (MODULE_KEY, STREAMS.index(name))
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence(seed, spawn_key=key)))

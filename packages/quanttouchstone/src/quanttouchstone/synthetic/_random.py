"""One random stream for each part of the demo data (spec 07, section 11)."""

import numpy as np

# Keeps these streams apart from those of any other module that is given the same seed.
MODULE_KEY = int.from_bytes(b"demo")

# The position of a name selects its stream. Add new names at the end and never reorder or
# remove one: that is what keeps the existing data unchanged when a new kind is added.
STREAMS = (
    "regime",
    "market",
    "sector",
    "company_traits",
    "company_noise",
    "pairs",
    "company_bars",
    "company_volume",
    "shares",
    "ratios",
    "dividends",
    "earnings",
    "bond",
    "metals",
    "metal_bars",
    "coin",
    "coin_bars",
    "crypto_sentiment",
)


def stream(seed: int, name: str) -> np.random.Generator:
    key = (MODULE_KEY, STREAMS.index(name))
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence(seed, spawn_key=key)))

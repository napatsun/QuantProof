"""One random stream for each part of the audit that draws numbers (spec 07, section 11)."""

import numpy as np

# Keeps these streams apart from those of any other module that is given the same seed.
MODULE_KEY = int.from_bytes(b"audi")

# The position of a name selects its stream. Add new names at the end, never reorder or remove one.
STREAMS = ("look_ahead", "simulated_markets")


def stream(seed: int, name: str) -> np.random.Generator:
    key = (MODULE_KEY, STREAMS.index(name))
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence(seed, spawn_key=key)))

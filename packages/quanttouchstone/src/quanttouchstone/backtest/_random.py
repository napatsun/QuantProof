"""One random stream for each strategy that draws numbers (spec 07, section 11)."""

import numpy as np

# Keeps these streams apart from those of any other module that is given the same seed.
MODULE_KEY = int.from_bytes(b"back")

# The position of a name selects its stream. Add new names at the end, never reorder or remove one.
STREAMS = ("random",)


def stream(seed: int, name: str) -> np.random.Generator:
    key = (MODULE_KEY, STREAMS.index(name))
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence(seed, spawn_key=key)))

"""One random stream for each part of Trade Check that draws numbers (spec 07, section 11)."""

import numpy as np

# Keeps these streams apart from those of any other module that is given the same seed.
MODULE_KEY = int.from_bytes(b"trad")

# The position of a name selects its stream. Add new names at the end, never reorder or remove one.
STREAMS = ("bootstrap",)


def stream_seed(seed: int, name: str) -> int:
    """A seed of our own for the sampler of `montecarlo`, which takes a seed and not a generator."""
    key = (MODULE_KEY, STREAMS.index(name))
    return int(np.random.SeedSequence(seed, spawn_key=key).generate_state(1, np.uint64)[0])

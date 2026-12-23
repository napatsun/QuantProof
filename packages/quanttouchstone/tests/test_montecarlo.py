"""Stationary block bootstrap (spec 07, section 6.1)."""

import subprocess
import sys

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from quanttouchstone.montecarlo import mean_block_length, stationary_bootstrap


def draw(size: int, block_length: float, seed: int = 42, rounds: int = 1_000) -> np.ndarray:
    return np.concatenate(list(stationary_bootstrap(size, block_length, seed=seed, rounds=rounds)))


# ---------- Block length ----------


@settings(deadline=None)  # the first example loads arch
@given(size=st.integers(1, 400), seed=st.integers(0, 1_000), persistence=st.floats(0, 0.999))
def test_block_length_stays_in_its_range(size: int, seed: int, persistence: float) -> None:
    values = np.random.default_rng(seed).normal(size=size)
    for t in range(1, size):
        values[t] += persistence * values[t - 1]
    assert 5 <= mean_block_length(values) <= max(5, size // 10)


@pytest.mark.parametrize(("size", "longest"), [(30, 5), (59, 5), (60, 6), (69, 6), (200, 20)])
def test_block_length_upper_limit(size: int, longest: int) -> None:
    walk = np.random.default_rng(1).normal(size=size).cumsum()  # as persistent as it gets
    assert mean_block_length(walk) == longest


def test_block_length_lower_limit() -> None:
    assert mean_block_length(np.random.default_rng(1).normal(size=1_000)) == 5


def test_block_length_is_politis_white_inside_the_range() -> None:
    from arch.bootstrap import optimal_block_length

    values = np.random.default_rng(3).normal(size=2_000)
    for t in range(1, len(values)):
        values[t] += 0.6 * values[t - 1]
    expected = optimal_block_length(values)["stationary"].iloc[0]
    assert 5 < expected < 200
    assert mean_block_length(values) == pytest.approx(expected)


@pytest.mark.parametrize(
    ("size", "expected"),
    [(8, 5), (60, 5), (1_000, 10), (3_375, 15)],  # round(T ** (1/3)), at least 5
)
def test_block_length_fallback(size: int, expected: int) -> None:
    """Equal values give NaN in Politis-White, and 8 values are too few for it."""
    assert mean_block_length(np.full(size, 0.01)) == expected


def test_arch_is_loaded_only_when_used() -> None:
    code = "import sys, quanttouchstone.metrics; sys.exit('arch' in sys.modules)"
    assert subprocess.run([sys.executable, "-c", code]).returncode == 0


# ---------- Resampling ----------


@pytest.mark.parametrize("rounds", [1, 249, 250, 251, 1_000])
def test_number_of_rounds(rounds: int) -> None:
    rows = draw(60, 5, rounds=rounds)
    assert rows.shape == (rounds, 60)
    assert rows.min() >= 0
    assert rows.max() < 60


def test_same_seed_same_rows() -> None:
    np.testing.assert_array_equal(draw(100, 7.5), draw(100, 7.5))
    assert not np.array_equal(draw(100, 7.5), draw(100, 7.5, seed=43))


def test_fewer_rounds_are_the_start_of_more_rounds() -> None:
    np.testing.assert_array_equal(draw(100, 7.5, rounds=500), draw(100, 7.5)[:500])


def test_blocks_have_the_mean_length_and_wrap_around() -> None:
    rows = draw(100, 8, rounds=5_000)
    continues = rows[:, 1:] == (rows[:, :-1] + 1) % 100
    # A new block starts with chance 1/8, and by luck at the next row in 1 of 100 cases.
    assert continues.mean() == pytest.approx(1 - 1 / 8 * 0.99, abs=0.003)
    assert (continues & (rows[:, 1:] == 0)).any()


def test_every_row_is_equally_likely() -> None:
    counts = np.bincount(draw(50, 5, rounds=20_000).ravel(), minlength=50)
    np.testing.assert_allclose(counts / counts.sum(), 1 / 50, rtol=0.05)


def test_block_length_of_one_draws_single_rows() -> None:
    rows = draw(100, 1, rounds=2_000)
    assert (rows[:, 1:] == (rows[:, :-1] + 1) % 100).mean() == pytest.approx(0.01, abs=0.002)


@pytest.mark.parametrize(
    "arguments",
    [
        {"size": 0},
        {"rounds": 0},
        {"seed": -1},
        {"block_length": 0.5},
        {"block_length": float("nan")},
        {"block_length": float("inf")},
    ],
)
def test_bad_arguments_fail_before_the_first_round(arguments: dict[str, float]) -> None:
    good = {"size": 60, "block_length": 5, "seed": 42, "rounds": 10}
    with pytest.raises(ValueError, match="must be"):
        stationary_bootstrap(**{**good, **arguments})

import importlib

import pytest

SUBPACKAGES = [
    "indicators",
    "metrics",
    "pairs",
    "portfolio",
    "backtest",
    "audit",
    "montecarlo",
    "synthetic",
    "sentiment",
    "tradecheck",
]


@pytest.mark.parametrize("name", SUBPACKAGES)
def test_subpackage_is_installed(name: str) -> None:
    importlib.import_module(f"quanttouchstone.{name}")

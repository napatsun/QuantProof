"""Hashes that tell which data and which code made a result (spec 07, section 11; 04, section 5)."""

import struct
from collections.abc import Iterable, Mapping
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd

from quanttouchstone.indicators._checks import Floats, check_index, finite_values, price_values

__all__ = ["CODE_VERSION", "code_version", "data_hash", "family_hash"]

PRICE_COLUMNS = ("open", "high", "low", "close", "adj_close")


def code_version(folder: Path) -> str:
    """First 12 characters of the SHA-256 of every `.py` file in `folder`.

    Paths are relative to `folder` and line ends count as LF, so the same code gives the same
    version on every machine.
    """
    files = {path.relative_to(folder).as_posix(): path for path in folder.rglob("*.py")}
    digest = sha256()
    for name in sorted(files):
        content = files[name].read_bytes().replace(b"\r\n", b"\n")
        digest.update(name.encode() + b"\0" + content + b"\0")
    return digest.hexdigest()[:12]


# Read once, when the process starts: a later change on disk is not the code that is running.
CODE_VERSION = code_version(Path(__file__).parent)


def data_hash(prices: Mapping[str, pd.DataFrame], rf: float | pd.Series, *, series: str) -> str:
    """SHA-256 of the prices of each symbol, warm-up included, and of the risk-free rate.

    `rf` is one yearly rate, or the yearly rate that was used on each measured day of the series
    with the code `series`. The volume is left out, because no strategy reads it.
    """
    digest = sha256()
    for symbol in sorted(prices, key=str.encode):
        table = prices[symbol]
        columns = [price_values(name, table[name]) for name in PRICE_COLUMNS]
        digest.update(b"prices\0" + symbol.encode() + b"\0" + _days(table.index, columns))
    if isinstance(rf, pd.Series):
        check_index("rf", rf.index)
        rates = _days(rf.index, [finite_values("rf", rf)])
        digest.update(b"rf\0series\0" + series.encode() + b"\0" + rates)
    else:
        digest.update(b"rf\0annual\0" + struct.pack("<d", rf))
    return digest.hexdigest()


def family_hash(hashes: Iterable[tuple[str, str]]) -> str:
    """SHA-256 of the pairs (`config_hash`, `data_hash`) of a family, for an audit report.

    One `config_hash:data_hash` per line, in the order of `config_hash`, without a last line end.
    """
    lines = [f"{config}:{data}" for config, data in sorted(hashes)]
    return sha256("\n".join(lines).encode()).hexdigest()


def _days(index: pd.Index, columns: list[Floats]) -> bytes:
    """The number of days, then the date and the numbers of each day."""
    rows = np.empty(len(index), dtype=[("date", "S10"), ("values", "<f8", (len(columns),))])
    rows["date"] = np.datetime_as_string(index.to_numpy(), unit="D")
    rows["values"] = np.column_stack(columns) + 0.0  # -0.0 becomes 0.0
    return struct.pack("<Q", len(index)) + rows.tobytes()

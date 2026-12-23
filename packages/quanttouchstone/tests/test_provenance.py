"""data_hash and code_version (spec 04, section 5; 07, section 11; 12, section 5)."""

import shutil
import struct
from hashlib import sha256
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
import quanttouchstone
from quanttouchstone.provenance import CODE_VERSION, code_version, data_hash

PACKAGE = Path(quanttouchstone.__file__).parent


def prices(**changes: Any) -> pd.DataFrame:
    """The made-up prices of spec 12, section 5."""
    table = {
        "open": [10, 10.5],
        "high": [11, 12],
        "low": [9.5, 10],
        "close": [10.5, 11.75],
        "adj_close": [10.25, 11.5],
        "volume": [100, 200],
    }
    index = pd.DatetimeIndex(changes.pop("days", ["2026-01-05", "2026-01-06"]))
    return pd.DataFrame(table | changes, index=index)


def rates(value: float, day: str = "2026-01-06") -> pd.Series:
    return pd.Series([value], index=pd.DatetimeIndex([day]))


def hashed(
    table: pd.DataFrame | None = None, rf: Any = 0.02, symbol: str = "DM01", series: str = "UST13W"
) -> str:
    return data_hash({symbol: prices() if table is None else table}, rf, series=series)


def test_data_hash_matches_the_spec() -> None:
    assert hashed() == "0c7b3a52c3a30a94d38d019fedf8dffe9e7f2548ba1085bec108a76c0359b4cf"
    assert (
        hashed(rf=rates(0.042))
        == "dfedd0ef0cd07bcd27aa67849a11536551a325e67e93ca97f029647f86b2059a"
    )


def test_data_hash_byte_by_byte() -> None:
    content = b"prices\0DM01\0" + struct.pack("<Q", 2)
    content += b"2026-01-05" + struct.pack("<5d", 10, 11, 9.5, 10.5, 10.25)
    content += b"2026-01-06" + struct.pack("<5d", 10.5, 12, 10, 11.75, 11.5)
    constant = content + b"rf\0annual\0" + struct.pack("<d", 0.02)
    series = content + b"rf\0series\0UST13W\0" + struct.pack("<Q", 1)
    series += b"2026-01-06" + struct.pack("<d", 0.042)
    assert hashed() == sha256(constant).hexdigest()
    assert hashed(rf=rates(0.042)) == sha256(series).hexdigest()


def test_data_hash_ignores_the_volume_only() -> None:
    assert hashed(prices(volume=[1, 2])) == hashed()
    assert hashed(prices().drop(columns="volume")) == hashed()
    changed = [
        hashed(prices(**{name: [value * (1 + 1e-15) for value in prices()[name]]}))
        for name in ("open", "high", "low", "close", "adj_close")
    ]
    changed += [
        hashed(prices(days=["2026-01-05", "2026-01-07"])),
        hashed(prices().iloc[:1]),
        hashed(symbol="DM02"),
        hashed(rf=0.03),
        hashed(rf=rates(0.02)),
        hashed(rf=rates(0.03)),
        hashed(rf=rates(0.02, day="2026-01-07")),
        hashed(rf=rates(0.02), series="OTHER"),
    ]
    assert len({hashed(), *changed}) == len(changed) + 1


def test_data_hash_sorts_the_symbols() -> None:
    one, two = prices(), prices(open=[1, 2])
    together = data_hash({"A": one, "B": two}, 0.02, series="UST13W")
    assert together == data_hash({"B": two, "A": one}, 0.02, series="UST13W")
    assert together != data_hash({"A": two, "B": one}, 0.02, series="UST13W")


def test_data_hash_refuses_a_missing_price() -> None:
    with pytest.raises(ValueError, match="high is missing"):
        hashed(prices(high=[11, None]))


def test_minus_zero_is_zero() -> None:
    assert hashed(rf=rates(-0.0)) == hashed(rf=rates(0.0))


def test_code_version_by_hand(tmp_path: Path) -> None:
    (tmp_path / "audit").mkdir()
    (tmp_path / "b.py").write_bytes(b"two\r\n")
    (tmp_path / "audit" / "gates.py").write_bytes(b"one\n")
    (tmp_path / "notes.txt").write_bytes(b"not code")
    expected = sha256(b"audit/gates.py\0one\n\0b.py\0two\n\0").hexdigest()[:12]
    assert code_version(tmp_path) == expected


def test_code_version_follows_the_code_only(tmp_path: Path) -> None:
    copy = tmp_path / "elsewhere" / "renamed"
    shutil.copytree(PACKAGE, copy)
    assert code_version(copy) == code_version(PACKAGE) == CODE_VERSION
    assert len(CODE_VERSION) == 12

    for path in copy.rglob("*.py"):
        path.write_bytes(path.read_bytes().replace(b"\r\n", b"\n").replace(b"\n", b"\r\n"))
    assert code_version(copy) == CODE_VERSION

    changed = copy / "backtest" / "__init__.py"
    original = changed.read_bytes()
    changed.write_bytes(original + b"# a comment\n")
    assert code_version(copy) != CODE_VERSION
    changed.write_bytes(original)
    assert code_version(copy) == CODE_VERSION
    changed.rename(copy / "backtest" / "moved.py")
    assert code_version(copy) != CODE_VERSION

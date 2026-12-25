"""The reports of all companies, read by a few threads."""

import csv
from collections.abc import Iterable, Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

from pipelines.providers.sec_edgar import _company as company
from pipelines.providers.sec_edgar._client import FetchError, Files, RefusedError
from pipelines.providers.sec_edgar._row import Fundamentals, make
from pipelines.providers.sec_edgar._rules import Row

THREADS = 4  # they share one pace


class ReferenceFileError(ValueError):
    """A row of data/reference is not complete. The text names the file and the symbol."""


@dataclass
class Result:
    rows: list[Fundamentals] = field(default_factory=list)
    unread: dict[str, str] = field(default_factory=dict)
    """Symbols whose reports could not be read now, with the reason. Nothing is known about them."""
    stopped: str | None = None
    """Why nothing more was asked, if the SEC refused or did not answer."""


class SecEdgar:
    name = "sec_edgar"

    def __init__(self, files: Files, classes: list[Row], approvals: list[Row]) -> None:
        self.files, self.classes, self.approvals = files, classes, approvals

    def get_fundamentals(self, symbols: Iterable[str], known: Mapping[str, int]) -> Result:
        """`known` has the CIKs of earlier runs, for a symbol that the list does not have now."""
        result = Result()
        symbols = list(symbols)
        try:
            listed = self.files.ciks()
        except RefusedError as error:
            return Result(unread=dict.fromkeys(symbols, "not asked"), stopped=str(error))
        except FetchError as error:
            problem = f"the list of CIKs: {error}"
            return Result(unread=dict.fromkeys(symbols, "not asked"), stopped=problem)
        companies: dict[int, list[str]] = {}  # one company can have several symbols
        for symbol in symbols:
            cik = listed.get(symbol.replace(".", "-"), known.get(symbol))
            if cik is None:
                result.unread[symbol] = "no CIK"
            else:
                companies.setdefault(cik, []).append(symbol)

        def read(item: tuple[int, list[str]]) -> Result:
            cik, names = item
            found = Result()
            for symbol in names:
                try:
                    values = company.values(self.files, symbol, cik, self.classes, self.approvals)
                    found.rows.append(make(symbol, cik, values))
                except RefusedError as error:
                    found.stopped = str(error)
                    found.unread[symbol] = "not asked"
                except FetchError as error:
                    found.unread[symbol] = str(error)
                except company.NoReportError:
                    found.unread[symbol] = "no 10-K or 10-Q"
                except (KeyError, TypeError, ValueError, AttributeError, SyntaxError) as error:
                    # ParseError of XML is a SyntaxError. The text could have values in it.
                    found.unread[symbol] = f"unexpected data ({type(error).__name__})"
            return found

        with ThreadPoolExecutor(THREADS) as pool:
            for part in pool.map(read, companies.items()):
                result.rows += part.rows
                result.unread |= part.unread
                result.stopped = result.stopped or part.stopped
        return result


def read_reference(folder: Path) -> tuple[list[Row], list[Row]]:
    """The share classes and the approvals. An approval that is still a draft is refused."""
    classes, approvals = (_read(folder / f"sec_share_{name}.csv") for name in FILES)
    for row in approvals:
        try:
            date.fromisoformat(row["approved_at"])
            complete = 0 < float(row["use_shares"]) <= float(row["cover_shares"])
        except TypeError, ValueError:
            complete = False
        if not (complete and row["reason"] and row["ratios"] in ("ok", "after_merger")):
            raise ReferenceFileError(f"sec_share_approvals.csv: the row of {row['symbol']}")
    return classes, approvals


FILES = ("classes", "approvals")


def _read(path: Path) -> list[Row]:
    with path.open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))

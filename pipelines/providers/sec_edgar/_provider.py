"""The reports of all companies, read by a few threads."""

import csv
from collections.abc import Callable, Iterable, Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, time
from pathlib import Path

from app.db.approvals import OWNER, Approval, Decisions

from pipelines.providers.sec_edgar import _company as company
from pipelines.providers.sec_edgar._client import FetchError, Files, RefusedError
from pipelines.providers.sec_edgar._row import Fundamentals, make
from pipelines.providers.sec_edgar._rules import Row

THREADS = 4  # they share one pace
NO_DECISIONS = Decisions([], frozenset())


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

    def __init__(
        self,
        files: Files,
        classes: list[Row],
        decisions: Decisions = NO_DECISIONS,
        clock: Callable[[], datetime] = lambda: datetime.now(UTC),
    ) -> None:
        self.files, self.classes, self.decisions, self.clock = files, classes, decisions, clock

    def get_fundamentals(self, symbols: Iterable[str], known: Mapping[str, int]) -> Result:
        """`known` has the CIKs of earlier runs, for a symbol that the list does not have now."""
        result = Result()
        symbols = list(symbols)
        now = self.clock()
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
                    values = company.values(
                        self.files, symbol, cik, self.classes, self.decisions, now
                    )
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


def read_classes(folder: Path) -> list[Row]:
    return _read(folder / "sec_share_classes.csv")


def read_approvals(folder: Path) -> list[Approval]:
    """What the owner approved before there was a table for it."""
    found = []
    for row in _read(folder / "sec_share_approvals.csv"):
        try:
            unvested, other_day = row["unvested_shares"], row["other_day"]
            one = Approval(
                symbol=row["symbol"],
                accession=row["accession"],
                cover_shares=float(row["cover_shares"]),
                cover_as_of=date.fromisoformat(row["cover_as_of"]),
                use_shares=float(row["use_shares"]),
                method=row["reason"],
                url=row["source"],
                decided_by=OWNER,
                decided_at=datetime.combine(
                    date.fromisoformat(row["approved_at"]), time(), tzinfo=UTC
                ),
                ratios=row["ratios"],
                unvested_shares=float(unvested) if unvested else None,
                other_day=date.fromisoformat(other_day) if other_day else None,
            )
            complete = 0 < one.use_shares <= one.cover_shares
        except KeyError, TypeError, ValueError:
            raise _not_complete(row) from None
        if not (complete and one.method and one.ratios in ("ok", "after_merger")):
            raise _not_complete(row)
        found.append(one)
    return found


def _not_complete(row: Row) -> ReferenceFileError:
    return ReferenceFileError(f"sec_share_approvals.csv: the row of {row.get('symbol') or '?'}")


def _read(path: Path) -> list[Row]:
    if not path.is_file():
        raise ReferenceFileError(f"{path.name} is missing")
    with path.open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))

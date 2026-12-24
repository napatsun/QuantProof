"""Trade Check: is a trading history better than luck? (spec 07, section 10)

`check_trades` and `check_equity` take the bytes of a CSV file and return summary numbers. They
write no file and log nothing. A file with a mistake raises `CsvInvalid`, which has row numbers,
column names and reason codes, but never a value from the file.
"""

from quanttouchstone.tradecheck.check import (
    AddedCost,
    Concentration,
    Costs,
    Drawdown,
    Luck,
    TradeCheck,
    check_equity,
    check_trades,
)
from quanttouchstone.tradecheck.messages import Message
from quanttouchstone.tradecheck.reader import CsvInvalid, Problem

__all__ = [
    "AddedCost",
    "Concentration",
    "Costs",
    "CsvInvalid",
    "Drawdown",
    "Luck",
    "Message",
    "Problem",
    "TradeCheck",
    "check_equity",
    "check_trades",
]

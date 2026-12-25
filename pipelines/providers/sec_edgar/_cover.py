"""How many shares on the cover of a report belong to the company itself or to its subsidiary.

Two ways to write it are known, those of ACN and of PCG:

    outstanding as of DAY was N (which number includes M issued shares held by the registrant)
    Common stock outstanding as of DAY: NAME: N* OTHER NAME: K *Includes M shares of common stock
    held by OTHER NAME.

Nothing is guessed: another number that could be left out, or words that are not known, make the
cover ambiguous, and then only the owner can approve.
"""

import html
import re
from dataclasses import dataclass
from datetime import date, datetime

FOUND, NOTHING, AMBIGUOUS, NOT_READ = "found", "nothing", "ambiguous", "not read"
NOT_FETCHED = "not fetched"  # there was no answer, the next run asks again
CLASSES = "several classes"  # each has its own number on the cover, so it is not read

COVER = 30_000  # characters of text without tags, the cover is in the first part of them
AROUND = 700  # characters after the count that can say something about it
BEFORE = 400
NEAR = 90  # characters between a number and the words that could be about it

NUMBER = r"(?<![\d,.$])\d{1,3}(?:,\d{3})+(?![\d,])"
DAY = r"[A-Z][a-z]+ \d{1,2}, \d{4}"
SELF = (
    r"(?:the registrant|the company|the issuer|(?:its|a) (?:wholly[- ]owned )?subsidiar(?:y|ies))"
)
WORDS = r"(?:[A-Za-z]+ ){0,3}"
ENDS = re.compile(
    r"documents incorporated|table of contents|part i\b|form 10-[qk]\b|this combined", re.IGNORECASE
)
LEAVES_OUT = r"(?:includ\w+|exclud\w+|net of|less|treasury)"
HELD_BY = r"(?:held|owned|repurchased|reacquired|(?:in|as) treasury)"


@dataclass(frozen=True)
class Cover:
    state: str
    left_out: float | None = None
    """The shares to leave out, only if the state is `found`."""
    words: str = ""
    """The words that say it, for the owner."""


def plain_text(body: bytes) -> str:
    """The visible text of the first part of a report, with single spaces."""
    text = body.decode("utf-8", "replace")
    text = re.sub(r"(?is)<ix:header.*?</ix:header>|<(style|script|title)\b.*?</\1>", " ", text)
    text = re.sub(r"<[^>]*>", " ", text)
    return re.sub(r"\s+", " ", html.unescape(text)).strip()[:COVER]


def read_cover(text: str, count: float, day: date) -> Cover:
    """What the cover says about the shares in `count`, which is its number in the XBRL file."""
    shown = f"{count:,.0f}"
    exactly = rf"(?<![\d,.]){re.escape(shown)}(?![\d,])"
    place = re.search(exactly, text)
    if not place:
        return Cover(NOT_READ)
    start, stop = place.span()
    end = ENDS.search(text, stop, stop + AROUND)
    after = text[stop : end.start() if end else stop + AROUND]
    if re.search(exactly, after):
        return Cover(AMBIGUOUS)
    days = list(re.finditer(DAY, text[max(0, start - BEFORE) : start]))
    about = _numbers_to_leave_out(after)
    if not about:
        return Cover(NOTHING)
    hit = _in_the_sentence(after) or _in_a_footnote(after)
    if hit is None or about != {hit[1]} or not days or _day(days[-1][0]) != day:
        return Cover(AMBIGUOUS)
    left_out = float(hit[1].replace(",", ""))
    if not 0 < left_out < count:
        return Cover(AMBIGUOUS)
    return Cover(FOUND, left_out, hit[0].strip(" *()."))


def _in_the_sentence(after: str) -> re.Match[str] | None:
    return re.match(
        rf" ?\(which (?:number )?includes ({NUMBER}) {WORDS}shares (?:of common stock )?"
        rf"held by {SELF} ?\)",
        after,
        re.IGNORECASE,
    )


def _in_a_footnote(after: str) -> re.Match[str] | None:
    """The holder must be a company that files the same report, so it has its own count there."""
    if not re.match(r" ?\*(?!\*)", after):
        return None
    hits = list(
        re.finditer(
            rf"(?<!\*)\* ?Includes ({NUMBER}) shares of common stock held by ([^.*\d]{{3,80}}?)\.",
            after,
        )
    )
    if len(hits) != 1 or after.count("*") != 2:
        return None
    holder = re.escape(hits[0][2].strip())
    beside = re.search(rf"{holder} ?:? ?{NUMBER}", after[: hits[0].start()])
    own = re.fullmatch(SELF, hits[0][2].strip(), re.IGNORECASE)
    return hits[0] if beside or own else None


def _numbers_to_leave_out(after: str) -> set[str]:
    """Every number that some words say is, or is not, a part of the count."""
    gap = r"(?:(?!\d{1,3},\d{3}).)"  # no other number between
    found = re.findall(rf"\b{LEAVES_OUT}\b{gap}{{0,{NEAR}}}?({NUMBER})", after, re.IGNORECASE)
    found += re.findall(rf"({NUMBER}){gap}{{0,{NEAR}}}?\b{HELD_BY}\b", after, re.IGNORECASE)
    return set(found)


def _day(text: str) -> date | None:
    try:
        return datetime.strptime(text, "%B %d, %Y").date()
    except ValueError:
        return None

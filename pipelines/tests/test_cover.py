"""The words of a cover. The wording is that of real reports, every number and name is made up."""

from datetime import date

import pytest

from pipelines.providers.sec_edgar._cover import (
    AMBIGUOUS,
    FOUND,
    NOT_READ,
    NOTHING,
    Cover,
    plain_text,
    read_cover,
)

DAY = date(2026, 12, 3)
OWN = (
    "The number of shares of the registrant's Class A ordinary shares, par value $0.0000225 per "
    "share, outstanding as of December 3, 2026 was 1,150,000 (which number includes 150,000 "
    "issued shares held by the registrant). The number of shares of the registrant's Class X "
    "ordinary shares, par value $0.0000225 per share, outstanding as of December 3, 2026 was "
    "3,673. Table of Contents Item 1 includes 999,999 shares held by the registrant"
)
JOINT = (
    "Indicate the number of shares outstanding of each of the issuer's classes of common stock, "
    "as of the latest practicable date. Common stock outstanding as of December 3, 2026: "
    "Parent Corporation: 1,150,000 * Made-Up Electric Company: 264,374 "
    "*Includes 150,000 shares of common stock held by Made-Up Electric Company."
)


def read(text: str, count: float = 1_150_000, day: date = DAY) -> Cover:
    return read_cover(text, count, day)


@pytest.mark.parametrize("text", [OWN, JOINT, JOINT.replace("0 *", "0*")])
def test_the_two_known_ways_to_write_it(text: str) -> None:
    found = read(text)
    assert (found.state, found.left_out) == (FOUND, 150_000)
    assert "150,000" in found.words


@pytest.mark.parametrize(
    "text",
    [
        "As of December 3, 2026, there were 1,150,000 shares of Common Stock outstanding.",
        "Common Stock, par value $.50 per share, outstanding as of December 3, 2026 was 1,150,000 "
        ". Made-Up, Inc. Form 10-Q includes 150,000 shares held by the registrant",
        "(December 3, 2026): Common Stock, $.01 Par Value, 1,150,000 shares outstanding "
        "Table of Contents 1,150,000 shares, 150,000 held in treasury",
        "Shares Outstanding at December 3, 2026 The Parent Par Value $0.01 Per Share 1,150,000 "
        "Subsidiary Power Company Par Value $40 Per Share 30,537,500",
    ],
)
def test_a_cover_that_leaves_nothing_out(text: str) -> None:
    assert read(text) == Cover(NOTHING)


@pytest.mark.parametrize(
    "text",
    [
        OWN.replace("December 3, 2026 was 1,150", "December 2, 2026 was 1,150"),  # another day
        OWN.replace("outstanding as of December 3, 2026 was 1,150", "outstanding was 1,150"),
        OWN.replace("held by the registrant)", "held by a trust for employees)"),
        OWN.replace("held by the registrant)", "held by the registrant and 9,000 by a trust)"),
        OWN.replace("includes", "excludes"),
        OWN.replace("includes 150,000", "includes 1,250,000"),
        OWN.replace("registrant). The", "registrant). It includes 20,000 restricted shares. The"),
        OWN.replace("registrant). The", "registrant). There are 1,150,000 shares. The"),
        JOINT.replace("held by Made-Up Electric Company.", "held by Big Fund Group."),
        JOINT.replace("1,150,000 *", "1,150,000"),  # the footnote is of another number
        JOINT.replace("264,374", "264,374 *"),
        JOINT + " *Includes 20,000 shares of common stock held by Made-Up Electric Company.",
        "As of December 3, 2026 there were 1,150,000 shares outstanding, net of 150,000 shares.",
        "As of December 3, 2026 there were 1,150,000 shares and 150,000 were held in treasury.",
    ],
)
def test_words_that_are_not_sure_are_ambiguous(text: str) -> None:
    assert read(text) == Cover(AMBIGUOUS)


def test_a_count_that_is_not_there() -> None:
    assert read(OWN, 1_150_001) == Cover(NOT_READ)
    assert read("", 1_150_000) == Cover(NOT_READ)
    assert read("$1,150,000,000 and 11,150,000") == Cover(NOT_READ)


def test_the_text_of_a_report() -> None:
    body = (
        b"<html><head><title>x</title></head><ix:header><p>1,150,000</p></ix:header><body>"
        b"<p>outstanding as of December&#160;3, 2026 was <ix:nonFraction id='a'>1,150,000"
        b"</ix:nonFraction>\n(which&nbsp;number includes 150,000 issued shares held by the "
        b"registrant).</p></body></html>"
    )
    text = plain_text(body)
    assert text.startswith("outstanding as of December 3, 2026 was 1,150,000 (which number")
    assert read(text).left_out == 150_000

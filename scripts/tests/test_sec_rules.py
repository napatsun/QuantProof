"""The rules of decision 0006. All numbers are made up and no test uses the network."""

from collections import Counter
from datetime import date
from pathlib import Path

import pytest
from spikes import open_data_check as sec
from spikes import sec_rules as rules


def row(
    key: str, rate: str = "1", listed: str = "", into: str = "A", **more: str
) -> dict[str, str]:
    base = {"class": key, "rate": rate, "listed_as": listed, "counts_in": into}
    return {**base, "rule": "written_rate", "average_covers": "", **more}


def found(
    counts: dict[str, float],
    basic: dict[str, float | None],
    rates: dict[str, float] | None = None,
    one: float | None = None,
    average: float | None = None,
) -> rules.Json:
    return {
        "shares": {
            "state": "ok" if one else "missing",
            "value": one,
            "basic": average,
            "balance": None,
        },
        "classes": {
            "counts": counts,
            "basic": basic,
            "balance": {},
            "rates": rates or {},
            "symbols": {},
        },
    }


TWO = [row("A", listed="TW.A"), row("B", "50"), row("C", listed="TW.C", into="C")]


def test_classes_are_added_with_the_written_rate() -> None:
    data = found({"A": 100, "B": 2, "C": 300}, {"A": 100, "B": 2, "C": 290})
    first = rules.shares(data, "TW.A", TWO)
    other = rules.shares(data, "TW.C", TWO)
    assert (first["company"], first["symbol"], first["compare"]) == (500, 200, 490)
    assert (other["company"], other["symbol"]) == (500, 300)  # the two symbols add up to one total


def test_a_class_without_economic_rights_does_not_count() -> None:
    known = [row("A", listed="TW"), row("B", "0", rule="no_economic_rights")]
    result = rules.shares(found({"A": 100, "B": 900}, {"A": 99}), "TW", known)
    assert (result["company"], result["compare"]) == (100, 99)


@pytest.mark.parametrize("counts", [{"A": 1.0}, {"A": 1.0, "B": 1.0, "C": 1.0, "D": 1.0}])
def test_other_classes_than_checked_are_held(counts: dict[str, float]) -> None:
    assert "changed" in rules.shares(found(counts, {}), "TW.A", TWO)["reason"]


def test_a_rate_that_moves_comes_from_the_report() -> None:
    known = [row("A", listed="TW"), row("B", "", rule="rate_in_xbrl")]
    counts: dict[str, float] = {"A": 100, "B": 10}
    assert rules.shares(found(counts, {}, {"B": 1.5}), "TW", known)["company"] == 115
    assert "no conversion rate" in rules.shares(found(counts, {}), "TW", known)["reason"]


def test_several_classes_need_a_reference() -> None:
    assert "no written rate" in rules.shares(found({"A": 1, "B": 1}, {}), "TW", [])["reason"]


def test_a_tiny_class_may_have_no_average() -> None:
    known = [row("A", listed="TW"), row("B")]
    assert rules.shares(found({"A": 5000, "B": 1}, {"A": 4990}), "TW", known)["compare"] == 4990
    assert rules.shares(found({"A": 5000, "B": 900}, {"A": 4990}), "TW", known)["compare"] is None


def approval(accession: str, use: str) -> dict[str, str]:
    return {"symbol": "TW", "accession": accession, "cover_shares": "115", "use_shares": use}


def test_a_count_far_from_the_average_is_held() -> None:
    near = {"company": 109.0, "symbol": 109.0, "compare": 100.0}
    distant = {"company": 115.0, "symbol": 115.0, "compare": 100.0}
    assert "reason" not in rules.hold(near, "TW", "1", [])
    assert rules.hold(distant, "TW", "1", [])["held"]
    assert "nothing" in rules.hold({**near, "compare": None}, "TW", "1", [])["reason"]


def test_an_approval_is_only_for_one_report_and_one_number() -> None:
    distant = {"company": 115.0, "symbol": 115.0, "compare": 100.0}
    assert "reason" not in rules.hold(distant, "TW", "1", [approval("1", "115")])
    assert rules.hold(distant, "TW", "1", [approval("1", "103")])["symbol"] == 103
    assert rules.hold(distant, "TW", "2", [approval("1", "115")])["held"]
    other = {**distant, "company": 130.0, "symbol": 130.0}
    assert rules.hold(other, "TW", "1", [approval("1", "115")])["held"]


def test_eps_of_the_listed_class_only() -> None:
    data = {"eps": {"state": "missing"}, "eps_classes": {"B": 2.0}, "classes": {"symbols": {}}}
    assert rules.eps(data, "TW", [row("B", listed="TW")]) == {"value": 2.0}
    assert "listed class" in rules.eps(data, "TW", [row("A", listed="TW")])["reason"]
    assert "listed class" in rules.eps(data, "TW", [])["reason"]


def debt(path: int, names: list[str], short: float | None, flags: list[str]) -> rules.Json:
    data = {"path": sec.DEBT_WHOLE[path], "names": names, "short": short, "flags": flags}
    return rules.debt({"debt": {**data, "value": 100}})


def test_unknown_short_term_debt_is_a_warning_and_never_zero() -> None:
    assert debt(1, ["LongTermDebt"], 30, []) == {"value": 130}
    assert debt(1, ["LongTermDebt"], None, []) == {"value": 100, "warning": rules.NO_SHORT_TERM}
    assert debt(1, ["LongTermDebt"], 0, []) == {"value": 100}  # reported as zero
    assert debt(0, ["DebtAndCapitalLeaseObligations"], 30, []) == {"value": 100}
    assert debt(2, ["LongTermDebtNoncurrent", "DebtCurrent"], 30, []) == {"value": 100}
    conflict = ["two formulas differ by 1.1 times or more"]
    assert "disagree" in debt(1, ["LongTermDebt"], 30, conflict)["reason"]
    assert rules.debt({"debt": {"path": "nothing"}}) == {"reason": "nothing"}


def test_short_term_debt_must_have_the_same_day() -> None:
    def fact(end: str, value: float) -> rules.Json:
        return {"end": end, "val": value, "form": "10-Q", "filed": "2026-10-30"}

    def company(end: str) -> rules.Json:
        facts = {"LongTermDebt": fact("2026-09-30", 100), "ShortTermBorrowings": fact(end, 30)}
        return {"facts": {"us-gaap": {n: {"units": {"USD": [f]}} for n, f in facts.items()}}}

    since = date(2026, 9, 20)
    assert sec.debt_facts(company("2026-09-30"), None, since)["short"] == 30
    assert sec.debt_facts(company("2026-09-25"), None, since)["short"] is None


def test_the_reference_file_is_complete() -> None:
    known = rules.read_csv(rules.CLASSES)
    keys = Counter((r["cik"], r["class"]) for r in known)
    assert max(keys.values()) == 1
    members = {r["symbol"] for r in rules.read_csv(sec.REFERENCE) if not r["valid_to"]}
    for r in known:
        assert r["source"].startswith("https://www.sec.gov/Archives/edgar/data/")
        date.fromisoformat(r["period"])
        date.fromisoformat(r["checked_at"])
        assert (r["cik"], r["counts_in"]) in keys
        assert not r["listed_as"] or r["listed_as"] in members
        assert (r["rate"] == "") == (r["rule"] == "rate_in_xbrl")
        assert (r["rate"] == "0") == (r["rule"] == "no_economic_rights")
        if r["rule"] == "equal_rights":  # one side is written, and no side is written as unequal
            sides = {r["dividends"], r["liquidation"]}
            assert "equal" in sides and sides <= {"equal", "not found"}
    assert len({r["cik"] for r in known if r["listed_as"]}) == len({r["cik"] for r in known})


def test_the_sample_is_the_same_every_time() -> None:
    members = [r["symbol"] for r in rules.read_csv(sec.REFERENCE) if not r["valid_to"]]
    first, again = rules.sample(members), rules.sample(members)
    assert first == again
    chosen = [s for group in first.values() for s in group]
    assert len(chosen) == len(set(chosen)) >= 20


def test_the_sample_needs_an_email(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(rules, "ciks", dict)
    monkeypatch.setattr(rules, "sample", lambda good: {})
    monkeypatch.setattr("sys.argv", ["x", "--sample", "--env-file", str(tmp_path / "none")])
    monkeypatch.setattr(sec, "percent", lambda part, whole: "0")
    assert rules.main() == 1
    assert "SEC_CONTACT_EMAIL: empty" in capsys.readouterr().out

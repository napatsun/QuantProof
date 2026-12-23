"""20 made-up news items, written by hand. They are the same for every seed.

The text must not claim a price, a price move, a profit, a dividend or a report date, because
that could disagree with the simulated data. It must not name a real company, person, place,
authority or publisher.
"""

from typing import NamedTuple

import pandas as pd

from quanttouchstone.synthetic._universe import LAST_DATE, SOURCE

PUBLISHER = "QuantTouchstone Demo News"
URL = "https://news.demo.invalid/{number:02d}"  # .invalid never leads to a real site (RFC 2606)


class Story(NamedTuple):
    days_ago: int  # before the last day of the data
    time: str  # UTC
    symbols: tuple[str, ...]
    title: str  # {DM01} becomes the name of that instrument
    summary: str


STORIES = (
    Story(
        0,
        "13:10",
        ("DM01",),
        "{DM01} opens a second testing laboratory",
        "The fictional company says the laboratory will shorten the time from design to launch. "
        "Running costs will rise before any new product is sold.",
    ),
    Story(
        2,
        "09:45",
        ("DM33", "DM34"),
        "{DM33} and {DM34} agree to share a parts warehouse",
        "The two fictional companies expect lower storage costs. Both will depend on a single "
        "site, so a disruption there would affect both.",
    ),
    Story(
        4,
        "15:30",
        ("DM40",),
        "{DM40} pauses one well for planned maintenance",
        "Work is expected to take six weeks. The company says supply contracts will be met from "
        "storage.",
    ),
    Story(
        7,
        "11:00",
        ("DMGOLD",),
        "Demo survey: savers show more interest in gold funds",
        "A fictional survey of 500 savers finds more people considering a gold fund as a reserve. "
        "Answers to a survey do not always turn into purchases.",
    ),
    Story(
        9,
        "08:20",
        ("DM17", "DM18", "DM20"),
        "Fictional regulator proposes larger reserves for lenders",
        "The proposal would ask lenders to keep more capital. Lenders could become safer and also "
        "lend less. Comments are open for 60 days.",
    ),
    Story(
        13,
        "14:05",
        ("DM09",),
        "{DM09} begins a late-stage trial of a new treatment",
        "The fictional trial will enrol 1,200 volunteers. Results are expected in two years and "
        "may be negative.",
    ),
    Story(
        16,
        "10:15",
        ("DM54", "DM55"),
        "Grid upgrade plan would raise spending by {DM54} and {DM55}",
        "The plan replaces old lines over five years. Costs come first, and the companies still "
        "need approval to recover them from customers.",
    ),
    Story(
        20,
        "12:40",
        ("DMCOIN",),
        "Demo Coin developers schedule a network update",
        "The update is meant to lower fees. Services that do not install it in time could stop "
        "working for a while.",
    ),
    Story(
        24,
        "16:00",
        ("DM25",),
        "{DM25} recalls one line of kitchen products",
        "The company found a faulty handle and offers a replacement. It has not estimated the "
        "cost of the recall.",
    ),
    Story(
        28,
        "09:05",
        ("DM47", "DM48"),
        "New recycling rule would change input costs for {DM47} and {DM48}",
        "The fictional rule asks producers to use more recycled material. Supply of that material "
        "is limited today.",
    ),
    Story(
        33,
        "13:50",
        ("DM03", "DM04"),
        "{DM03} and {DM04} join the same open standard for connectors",
        "One standard could lower development costs for both fictional companies. It could also "
        "make it easier for customers to switch between them.",
    ),
    Story(
        37,
        "11:25",
        ("DMBOND",),
        "Fictional central bank keeps its policy rate unchanged",
        "The bank says it wants to see more data before its next step. Bond funds are sensitive "
        "to changes in the expected path of rates.",
    ),
    Story(
        42,
        "07:55",
        ("DM35",),
        "Workers at {DM35} vote on a new contract",
        "The offer includes higher pay and longer shifts. A rejection could lead to a strike at "
        "two factories.",
    ),
    Story(
        47,
        "15:15",
        ("DM10", "DM11"),
        "Fictional health agency simplifies approval of medical devices",
        "Shorter reviews could help {DM10} and {DM11} launch sooner. They would also help new "
        "competitors.",
    ),
    Story(
        52,
        "10:35",
        ("DMSILVER",),
        "Demo solar makers test panels that need less silver",
        "Lower use per panel could reduce industrial demand. More panels sold could offset that.",
    ),
    Story(
        58,
        "12:10",
        ("DM02",),
        "{DM02} names a new head of security after a service outage",
        "The outage lasted three hours. The company says no customer data was lost and has "
        "started an outside review.",
    ),
    Story(
        64,
        "14:45",
        ("DM41", "DM42"),
        "Storm closes a fictional port used by {DM41} and {DM42}",
        "Deliveries are delayed by about a week. Both companies say they have other routes at a "
        "higher cost.",
    ),
    Story(
        70,
        "08:50",
        ("DM26", "DM27"),
        "Demo shoppers move to smaller packs, survey finds",
        "Smaller packs cost more per unit but less per visit. The effect on {DM26} and {DM27} "
        "depends on their product mix.",
    ),
    Story(
        77,
        "11:40",
        ("DM19",),
        "{DM19} closes a third of its branches and expands its app",
        "The company expects lower costs after next year. Closing the branches costs money first, "
        "and some customers may leave.",
    ),
    Story(
        84,
        "09:30",
        ("DM36", "DM49"),
        "{DM36} signs a ten-year supply agreement with {DM49}",
        "The agreement fixes volumes but not prices. It gives both fictional companies more "
        "certainty and less room to change plans.",
    ),
)


def news_items(names: dict[str, str]) -> pd.DataFrame:
    """`names` maps each symbol to its English name."""
    rows = []
    for number, story in enumerate(STORIES, start=1):
        hours, minutes = map(int, story.time.split(":"))
        published = LAST_DATE - pd.Timedelta(days=story.days_ago)
        published += pd.Timedelta(hours=hours, minutes=minutes)
        rows.append(
            {
                "is_demo": True,
                "url": URL.format(number=number),
                "title": story.title.format_map(names),
                "publisher": PUBLISHER,
                "published_at": published.tz_localize("UTC"),
                "summary": story.summary.format_map(names),
                "symbols": list(story.symbols),
                "source": SOURCE,
            }
        )
    return pd.DataFrame(rows)

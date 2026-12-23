"""Demo sentiment: the real formula on demo prices, and a made-up index for the coin."""

import math

import numpy as np
import pandas as pd

from quanttouchstone.indicators._checks import Floats
from quanttouchstone.sentiment import COMPONENTS, sentiment_score
from quanttouchstone.synthetic._random import stream
from quanttouchstone.synthetic._universe import COMPANIES, EVERY_DAY, SOURCE, WEEKDAYS

EQUITY_KIND = "qts_us"
CRYPTO_KIND = "crypto_fng"

CRYPTO_KEEP = 0.95  # part of the distance from the middle that is left after one day
CRYPTO_NOISE = 0.3


def sentiment_daily(seed: int, close: Floats, index: Floats, bond: Floats) -> pd.DataFrame:
    """One row for each day with a score. Days in the warm-up have no row."""
    scores = sentiment_score(
        pd.Series(index, index=WEEKDAYS),
        pd.Series(bond, index=WEEKDAYS),
        pd.DataFrame(close, index=WEEKDAYS, columns=list(COMPANIES)),
    ).dropna(subset=["score"])
    equity = pd.DataFrame(
        {
            "kind": EQUITY_KIND,
            "date": scores.index,
            "score": scores["score"].to_numpy(),
            "components": [_components(row) for row in scores.to_dict("records")],
        }
    )
    crypto = pd.DataFrame(
        {
            "kind": CRYPTO_KIND,
            "date": EVERY_DAY,
            "score": _crypto_scores(stream(seed, "crypto_sentiment")),
            "components": [{} for _ in EVERY_DAY],
        }
    )
    result = pd.concat([equity, crypto], ignore_index=True)
    result.insert(0, "is_demo", True)
    result["sources"] = [[SOURCE] for _ in range(len(result))]
    return result


def _components(row: dict[str, float]) -> dict[str, float | int | None]:
    """Ready for JSON, which has no NaN."""
    parts: dict[str, float | int | None] = {
        name: None if math.isnan(row[name]) else float(row[name]) for name in COMPONENTS
    }
    parts["components_used"] = int(row["components_used"])
    parts["breadth_stocks"] = int(row["breadth_stocks"])
    return parts


def _crypto_scores(random: np.random.Generator) -> Floats:
    """Whole numbers from 0 to 100 that return to 50."""
    shocks = CRYPTO_NOISE * random.standard_normal(len(EVERY_DAY))
    level = np.zeros(len(EVERY_DAY))
    for t in range(1, len(level)):
        level[t] = CRYPTO_KEEP * level[t - 1] + shocks[t]
    scores: Floats = np.round(100 / (1 + np.exp(-level)))
    return scores

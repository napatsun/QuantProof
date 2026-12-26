"""Delete what is over its time (spec 10, section 5, step 10).

Only the jobs of the demo have an end in phase 1. News (90 days) comes with the news in phase 4, and
`visitor_daily` (2 days) with phase D. Nothing of the owner is ever deleted here: a sensitivity
run in `jobs` is needed to count trials (spec 04, section 5).
"""

from datetime import datetime

from sqlalchemy import Connection, text

from pipelines.jobs._runs import Run, recorded

JOB, PROVIDER = "cleanup", "local"


def delete_expired(connection: Connection, now: datetime) -> Run:
    with recorded(connection, JOB, PROVIDER) as run:
        run.received = connection.execute(
            text("DELETE FROM jobs WHERE scope = 'demo' AND expires_at <= :now"), {"now": now}
        ).rowcount
    return run

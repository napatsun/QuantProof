import os
from functools import lru_cache

from sqlalchemy import Engine, create_engine


@lru_cache(maxsize=1)
def get_engine() -> Engine:
    """Created on first use, so the API can start without a database."""
    return create_engine(
        os.environ.get("DATABASE_URL", ""),
        pool_pre_ping=True,
        connect_args={"connect_timeout": 3},
    )

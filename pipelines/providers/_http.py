"""Requests to public sources that need no key and no name."""

import time
from collections.abc import Callable

import httpx2 as httpx

WAITS = (30, 120, 600)  # seconds after a 429 (spec 03, section 3.3)
AGENT = "personal-research"

type Get = Callable[[str], bytes]


class SourceError(Exception):
    """The source did not give its data. The text is safe to print and to store."""


def make_get(
    transport: httpx.BaseTransport | None = None, sleep: Callable[[float], None] = time.sleep
) -> Get:
    """No redirects to another place, and no proxy or .netrc from the environment."""
    http = httpx.Client(
        headers={"User-Agent": AGENT},
        timeout=60,
        transport=transport,
        follow_redirects=False,
        trust_env=False,
    )

    def get(url: str) -> bytes:
        for wait in (*WAITS, None):
            try:
                response = http.get(url)
            except httpx.TimeoutException:
                raise SourceError("timeout") from None
            except httpx.HTTPError as error:
                raise SourceError(f"no connection ({type(error).__name__})") from None
            if response.status_code == 200:
                return response.content
            if response.status_code != 429 or wait is None:
                break
            sleep(wait)
        raise SourceError(f"status {response.status_code}")

    return get

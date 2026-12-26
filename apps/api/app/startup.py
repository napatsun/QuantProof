"""Checks that must pass before the API starts (spec 02, section 9)."""

import os
from collections.abc import Mapping

MIN_SECRET_BYTES = 32
THAI_RATE = "RF_THB_ANNUAL"
LOWEST_RATE, HIGHEST_RATE = -0.05, 0.25  # of a yearly risk-free rate (spec 05, section 4.1)


class StartupError(RuntimeError):
    """The environment is not safe to start with. Never contains a secret value."""


def check_environment(env: Mapping[str, str]) -> None:
    run_mode = env.get("RUN_MODE", "local")
    if run_mode not in ("local", "hosted"):
        raise StartupError("RUN_MODE must be 'local' or 'hosted'")

    required = ["API_JWT_SECRET"]
    if run_mode == "hosted":
        required.append("VISITOR_TICKET_SECRET")

    for name in required:
        value = env.get(name, "").strip()
        if not value:
            raise StartupError(f"{name} is empty")
        if len(value.encode()) < MIN_SECRET_BYTES:
            raise StartupError(f"{name} is shorter than {MIN_SECRET_BYTES} bytes")

    if "*" in env.get("WEB_ORIGIN", ""):
        raise StartupError("WEB_ORIGIN must be one address, not a pattern")
    thai_rate(env)


def thai_rate(env: Mapping[str, str]) -> float | None:
    """The yearly rate that the owner wrote down. There is no default: None is "not known"."""
    value = env.get(THAI_RATE, "").strip()
    if not value:
        return None
    try:
        rate = float(value)
    except ValueError:
        rate = float("nan")
    if not LOWEST_RATE <= rate <= HIGHEST_RATE:
        raise StartupError(
            f"{THAI_RATE} must be a yearly rate from {LOWEST_RATE} to {HIGHEST_RATE}, like 0.015"
        )
    return rate


def is_hosted() -> bool:
    return os.environ.get("RUN_MODE", "local") == "hosted"

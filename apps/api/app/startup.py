"""Checks that must pass before the API starts (spec 02, section 9)."""

from collections.abc import Mapping

MIN_SECRET_BYTES = 32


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

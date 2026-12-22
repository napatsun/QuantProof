"""Create .env on the first run and fill in missing signing secrets (spec 02, section 9).

Existing values are never changed and no value is ever printed.
"""

import argparse
import os
import re
import secrets
import tempfile
from pathlib import Path

GENERATED_SECRETS = ("API_JWT_SECRET", "AUTH_SECRET")
OWNER_ONLY = 0o600


def fill_secret(text: str, name: str) -> str:
    """Return text with a random value for name, or unchanged if it already has a value."""
    assignment = re.compile(
        rf"^(?P<key>[ \t]*(?:export[ \t]+)?{name}[ \t]*=)(?P<value>[^\r\n]*)", re.MULTILINE
    )
    matches = list(assignment.finditer(text))
    if any(not is_empty(match["value"]) for match in matches):
        return text
    value = secrets.token_hex(32)
    if matches:
        last = matches[-1]
        return f"{text[: last.start()]}{last['key']}{value}{text[last.end() :]}"
    newline = "" if not text or text.endswith("\n") else "\n"
    return f"{text}{newline}{name}={value}\n"


def is_empty(raw: str) -> bool:
    return re.fullmatch(r"""\s*(""|'')?\s*(#.*)?""", raw) is not None


def write_private(path: Path, content: bytes) -> None:
    """Replace path in one step, so a crash cannot leave a half-written file."""
    descriptor, temporary = tempfile.mkstemp(prefix=".env.", dir=path.parent)  # mode 0600
    try:
        with os.fdopen(descriptor, "wb") as file:
            file.write(content)
        os.replace(temporary, path)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise


def setup_env(root: Path) -> None:
    path = (root / ".env").resolve()
    created = not path.exists()
    original = (root / ".env.example" if created else path).read_bytes()

    text = original.decode()
    filled = []
    for name in GENERATED_SECRETS:
        updated = fill_secret(text, name)
        if updated != text:
            filled.append(name)
            text = updated

    if created or filled:
        write_private(path, text.encode())
    elif path.stat().st_mode & 0o777 != OWNER_ONLY:
        path.chmod(OWNER_ONLY)

    print(".env: created from .env.example" if created else ".env: already exists")
    for name in filled:
        print(f".env: generated a random {name}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent.parent)
    setup_env(parser.parse_args().root)

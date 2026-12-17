"""Shared validation for the standalone LAN tools."""

import os
import re
import stat
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import IO


def validate_id(value: str) -> str:
    if not isinstance(value, str) or not re.fullmatch("[0-9a-f]{32}", value):
        raise ValueError("invalid LAN identifier")
    return value


def validate_uri(uri: str) -> None:
    if (
        not isinstance(uri, str)
        or not uri.strip()
        or len(uri.encode()) > 1024
        or re.search(r"[\x00-\x1f\x7f\\]", uri)
        or {".", ".."}.intersection(uri.split("/"))
    ):
        raise ValueError("invalid object URI")


def validate_token(token: str) -> str:
    if not token or not token.isascii() or not token.isprintable():
        raise ValueError("expected printable ASCII token")
    return token


def read_token(path: Path) -> str:
    fd = os.open(
        path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    )
    with os.fdopen(fd, "r", encoding="ascii") as stream:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or (
            os.name == "posix" and stat.S_IMODE(info.st_mode) != 0o600
        ):
            raise PermissionError("expected a regular 0600 token file")
        return validate_token(stream.read().rstrip("\r\n"))


@contextmanager
def atomic_output(path: Path) -> Iterator[IO[bytes]]:
    """Only replace an existing file after the complete output is durable."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temp: Path | None = None
    try:
        with NamedTemporaryFile(dir=path.parent, prefix=".", delete=False) as stream:
            temp = Path(stream.name)
            yield stream
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp, path)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)

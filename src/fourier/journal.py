"""The one file that says whether an accept or undo of a trial is under way: <home>/accept.json (cli/accept.py).

{"v", "id", "kind": "accept" or "undo", "stage": "going" or "done"}, only ever replaced whole. While it says going, some of the home's
files and some of the master's may be of one version and some of the other, so nothing but cli/accept.py may read or write them:
the root command finishes it before it reads your settings (cli/_app.py), and a script that skips that stops here (check).
"""
from __future__ import annotations

import json
import os
from pathlib import Path

from .guards import UnsafePath
from .paths import home_path

VERSION = 1
_SEEN: list = []            # which file, and what it said when this command read the settings (seen)


class Unfinished(UnsafePath):
    """An accept or undo was cut off (a user error: one line)."""


def path() -> Path:
    return home_path("accept.json")


def read() -> dict | None:
    """What the file says, or None when nothing was ever accepted here."""
    try:
        doc = json.loads(path().read_text())
    except FileNotFoundError:
        return None
    except (OSError, ValueError) as e:
        raise Unfinished(f"{path()}, which says whether an accept is under way, can't be read ({e})") from e
    if doc.get("v") != VERSION:
        raise Unfinished(f"{path()} was written by another version of Fourier: finish with that one")
    return doc


def going() -> dict | None:
    doc = read()
    return doc if doc and doc["stage"] == "going" else None


def check() -> None:
    """Stops while an accept or undo is going."""
    if doc := going():
        raise Unfinished(f"the {doc['kind']} of a trial was cut off. Any `fourier` command finishes it first, such as `fourier trial finish`")


def write(doc) -> None:
    """Replaces the file whole, and returns once the disk has it."""
    p = path()
    with open(p.with_name(p.name + ".tmp"), "w") as f:
        f.write(json.dumps(doc))
        f.flush()
        os.fsync(f.fileno())
    os.replace(f.name, p)
    fd = os.open(p.parent, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def seen() -> None:
    """The settings are about to be read: remember which version they're of."""
    _SEEN[:] = [path(), read()]


def moved_on() -> bool:
    """Whether an accept or undo has run since this command read its settings."""
    return _SEEN[:1] == [path()] and read() != _SEEN[1]

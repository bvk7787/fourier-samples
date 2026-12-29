"""What a build starts from: the previous build, your ratings and the library's database.

One that isn't there yet is a first build. One that is there and can't be read stops the build
(Unreadable): going on without it would drop the picks it holds, or the ratings.
"""
from __future__ import annotations

import os
import re
import sqlite3
from contextlib import contextmanager

from sqlalchemy.exc import SQLAlchemyError

from ..guards import UnsafePath
from . import manifests


class Unreadable(UnsafePath):
    """Something a build starts from is there and can't be read (a user error: one line). As an
    UnsafePath, one a worker meets stops the whole build (curate/parallel.py)."""


def _why(e: BaseException) -> str:
    e = getattr(e, "orig", None) or e                   # (SQLAlchemy's adds the whole query)
    return (str(e).strip().splitlines() or [type(e).__name__])[0]


def previous_build() -> dict | None:
    """The latest archived build (builddiff.latest_archived), or None before the first."""
    from ..places import master_dir
    from .builddiff import latest_archived
    last = latest_archived()
    if last is None:
        return None
    try:
        doc = manifests.read(last)
        if not isinstance(doc.get("categories"), dict):
            raise ValueError("it lists no categories")
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as e:
        raise Unreadable(f"the previous build, {last}, can't be read ({_why(e)}), so its picks can't be kept. "
                         f"Put back a good copy ({master_dir()}/manifest.json is one, if that master is from "
                         f"the same build), or move it out of that folder to start from the build before "
                         f"it.") from e
    return doc


def keeps() -> dict:
    """ratings.keep_pins(), which answers {} for ratings it can't read."""
    from .ratings import default_store, keep_pins, load_store
    try:
        load_store()
        return keep_pins()
    except Unreadable:
        raise
    except (KeyError, TypeError, AttributeError) as e:
        raise ratings_unreadable(default_store(), e) from e


def ratings_unreadable(path, e) -> Unreadable:
    return Unreadable(f"your ratings, {path}, can't be read ({_why(e)}). Put back a good copy, then run this "
                      f"again.")


@contextmanager
def database():
    """Around a read of the library's database."""
    try:
        yield
    except (sqlite3.Error, SQLAlchemyError) as e:
        raise _database_unreadable(e) from e


def _database_unreadable(e) -> Unreadable:
    from ..db.session import db_path_in_use
    return Unreadable(f"the library's database, {db_path_in_use()}, can't be read ({_why(e)}). Close what "
                      f"else is using it, or put back a good copy, then run this again.")


def as_unreadable(e: Exception) -> Exception:
    """A command's error, as an Unreadable when the database is locked or damaged (an error of the code's
    own, like a column that isn't there, stays as it is: it's for a bug report)."""
    if isinstance(e, (sqlite3.Error, SQLAlchemyError)) and re.search(r"locked|malformed|not a database|unable to open", _why(e)):
        return _database_unreadable(e)
    return e


def check() -> None:
    """Reads the previous build and the ratings once before a whole build, so one that can't be read is
    said once and not by every category."""
    if not os.environ.get("FOURIER_NO_STICKY"):
        previous_build()
    keeps()

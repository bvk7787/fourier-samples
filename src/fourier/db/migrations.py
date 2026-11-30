"""The schema version a database is at, and the numbered migrations after version 3.

A database records its version in `schema_version`. init_db creates the models' tables and
adds any nullable column a model gained (session._add_missing_columns); a change that needs
more than that (a new table from raw SQL, a data move, a column rename) is a numbered
migration in MIGRATIONS, applied once, in order, inside a transaction. Migrations only add:
tables, columns, rows. There are none after version 3 yet.

Version 3 is the oldest schema this code opens (BASE). A new database starts there. An older
one (schema_version under 3, or tables and no schema_version) stops with one line
(OlderHomeError): move it aside, and a build makes a new one.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from sqlalchemy import text
from sqlalchemy.engine import Engine

BASE = 3


class OlderHomeError(RuntimeError):
    """The database is older than BASE, which this code no longer migrates (a user error: one line)."""


@dataclass(frozen=True)
class Migration:
    version: int
    what: str
    run: Callable | None = None          # run(connection); None: nothing to change


MIGRATIONS: tuple[Migration, ...] = ()
LATEST = MIGRATIONS[-1].version if MIGRATIONS else BASE


def current(engine: Engine) -> int:
    """The version this database is at: 0 when it has no schema_version."""
    try:
        with engine.connect() as conn:
            v = conn.execute(text("SELECT MAX(version) FROM schema_version")).scalar()
        return int(v or 0)
    except Exception:
        return 0


def check(engine: Engine, path: Path | str) -> None:
    """Before init_db creates any table: stamp a new (empty) database at BASE, and stop with
    one line on one older than BASE. Nothing in an older database changes."""
    with engine.begin() as conn:
        tables = {r[0] for r in conn.execute(text("SELECT name FROM sqlite_master WHERE type = 'table'"))}
        if not tables:
            conn.execute(text("CREATE TABLE IF NOT EXISTS schema_version (version INTEGER NOT NULL, applied_at TEXT NOT NULL)"))
            _stamp(conn, BASE)
            return
    v = current(engine) if "schema_version" in tables else 0
    if v < BASE:
        raise OlderHomeError(
            f"the database at {path} is from an older Fourier (schema v{v}), which this version "
            f"doesn't migrate; move it aside and run `fourier build` to rebuild it (as long as a "
            f"first build).")


def _stamp(conn, version: int) -> None:
    conn.execute(text("INSERT INTO schema_version (version, applied_at) VALUES (:v, :t)"),
                 {"v": version, "t": time.strftime("%Y-%m-%dT%H:%M:%S")})


def migrate(engine: Engine) -> list[int]:
    """Apply the migrations this database hasn't had (check has passed). Returns the versions
    applied."""
    have = current(engine)
    done = []
    for m in MIGRATIONS:
        if m.version <= have:
            continue
        with engine.begin() as conn:
            if m.run is not None:
                m.run(conn)
            _stamp(conn, m.version)
        done.append(m.version)
    return done

"""Database session management."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from contextlib import contextmanager
from typing import Generator

from sqlalchemy import URL, create_engine, event, text
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker

from .models import Base

_engine: Engine | None = None
_SessionLocal: sessionmaker | None = None
_PATH: Path | str | None = None      # use_db(): the database the first use opens
_READ_ONLY: Path | None = None        # read_only(): this database opens read-only
_RO_ENGINE: Engine | None = None      # ...and the engine that did


class DuckDBHomeError(RuntimeError):
    """The database is a DuckDB file, which Fourier no longer reads (a user error: one line)."""


def default_db_path() -> Path:
    """Where the default DB is, without creating anything: <FOURIER_HOME>/library.db
    (FOURIER_HOME defaults to ~/.fourier). A home an older version gave a DuckDB database,
    library.duckdb, answers with that file, so opening it says what to do (check_sqlite)."""
    from ..paths import fourier_home
    duckdb_path = fourier_home() / "library.duckdb"
    return duckdb_path if duckdb_path.exists() else fourier_home() / "library.db"


def check_sqlite(path: Path) -> None:
    """Stop with one line when the database at path is a DuckDB file (DUCK at bytes 8 to 11,
    as ingest.sononym reads it). A new or empty file, or a SQLite one, passes."""
    try:
        with open(path, "rb") as f:
            header = f.read(16)
    except OSError:
        return
    if header[8:12] == b"DUCK":
        raise DuckDBHomeError(
            f"the database at {path} is DuckDB, which Fourier no longer reads. Move it aside and "
            f"run `fourier build` to rebuild it from Sononym, which analyzes the library again (as "
            f"long as a first build).")


def get_db_path() -> Path:
    """The default DB location (default_db_path), its folder created."""
    path = default_db_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def use_db(db_path: Path | str | None = None) -> None:
    """Point this process at a database without opening it: the first get_engine() or
    get_session() opens it (creating it when it's new), so a command that never reads the
    database (--help, doctor on a new machine) leaves no file behind."""
    global _engine, _SessionLocal, _PATH, _READ_ONLY
    _PATH, _engine, _SessionLocal, _READ_ONLY = db_path, None, None, None


def read_only() -> bool:
    """Open this process's database read-only from now on (build --dry-run): nothing is
    created, migrated or written, so even its modification time stays. False, and nothing
    changes, when there's no database yet or its schema is behind this code's (it opens
    as usual then: brought up to date, or stopped when it's older than version 3)."""
    global _engine, _SessionLocal, _READ_ONLY
    path = db_path_in_use()
    if not path.exists():
        return False
    if _engine is not None:          # one configuration per database file in a process
        _engine.dispose()
        _engine = _SessionLocal = None
    from .migrations import LATEST, current
    try:
        eng = _open(path)
        ok = current(eng) == LATEST and not _missing_columns(eng)
        eng.dispose()
    except Exception:
        ok = False
    if not ok:
        return False
    _READ_ONLY = path
    return True


def peek(sql: str):
    """One value from the database, read through a read-only connection that is closed again
    (a check before a command opens it; a dry run then leaves the file as it was). None when
    there's no database, or it can't be read that way."""
    path = db_path_in_use()
    if _engine is not None or not path.exists():
        if _engine is None:
            return None
        with _engine.connect() as conn:
            return conn.execute(text(sql)).scalar()
    try:
        eng = _open(path)
        try:
            with eng.connect() as conn:
                return conn.execute(text(sql)).scalar()
        finally:
            eng.dispose()
    except Exception:
        return None


@contextmanager
def shared_with_workers(db_path: Path | str) -> Generator[None, None, None]:
    """While worker processes read this database (open_in_worker): this process closes its
    own connections and reads it read-only too, then opens it as before."""
    if is_read_only():                   # read-only already (a dry run): nothing to hand over
        yield
        return
    path = Path(db_path)
    if _engine is not None:
        _engine.dispose()
    use_db(path)
    if not read_only():
        raise RuntimeError("the database couldn't be opened read-only for the worker "
                           "processes; run with -j 1")
    try:
        yield
    finally:
        if _engine is not None:
            _engine.dispose()
        use_db(path)


def open_in_worker(db_path: Path | str) -> None:
    """A worker process's database, read-only beside its parent's (shared_with_workers). A
    forked worker's copy of the parent's engine is the parent's to close: it is dropped
    unclosed."""
    if _engine is not None:
        _engine.dispose(close=False)
    use_db(db_path)
    if not read_only():
        raise RuntimeError(f"the database at {db_path} didn't open read-only in a worker process")


def is_read_only() -> bool:
    """Whether this process's database is open read-only (read_only())."""
    return _engine is not None and _engine is _RO_ENGINE


def db_path_in_use() -> Path:
    """The database this process uses or will open (use_db's, else the default)."""
    if _engine is not None and _engine.url.database:
        return Path(_engine.url.database)
    return Path(_PATH) if _PATH else default_db_path()


def db_exists() -> bool:
    """Whether the database this process uses is there yet (nothing is created)."""
    return _engine is not None or db_path_in_use().exists()


def get_engine() -> Engine:
    """Return the current engine, initializing with defaults if needed."""
    if _engine is None:
        init_db(_PATH)
    return _engine  # type: ignore[return-value]


def _engine_on(path: Path, **params: str) -> Engine:
    """An engine on the SQLite file at path, each connection opened through its file: URI
    (paths.sqlite_uri, with these parameters), so a #, ? or % in the path is part of the
    name. Its URL holds the plain path, which db_path_in_use reads back."""
    from ..paths import sqlite_uri
    uri = sqlite_uri(path, **params)
    return create_engine(URL.create("sqlite", database=str(path)), echo=False,
                         creator=lambda: sqlite3.connect(uri, uri=True, check_same_thread=False))


def _open(path: Path) -> Engine:
    """An engine on an existing database, opened read-only (nothing created or migrated)."""
    check_sqlite(path)
    return _engine_on(path, mode="ro")


def init_db(db_path: Path | str | None = None) -> Engine:
    """Initialize the database, creating tables if needed (read_only(): open it as it is)."""
    global _engine, _SessionLocal

    from .. import journal
    journal.check()                     # (a script that imports this skips the root command, which finishes a cut-off accept)
    global _RO_ENGINE
    if _READ_ONLY is not None and Path(db_path or default_db_path()) == _READ_ONLY:
        _engine = _RO_ENGINE = _open(_READ_ONLY)
        _SessionLocal = sessionmaker(bind=_engine, expire_on_commit=False)
        return _engine
    path = Path(db_path) if db_path else get_db_path()

    check_sqlite(path)
    from .migrations import check, migrate
    first = _engine_on(path)            # an older database stays as it was
    try:
        check(first, path)
    finally:
        first.dispose()
    _engine = _engine_on(path)

    @event.listens_for(_engine, "connect")
    def set_sqlite_pragma(dbapi_conn, _):
        cursor = dbapi_conn.cursor()
        cursor.execute("PRAGMA journal_mode=WAL")
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.execute("PRAGMA cache_size=-64000")  # 64MB cache
        cursor.close()

    Base.metadata.create_all(_engine)
    _add_missing_columns(_engine)
    migrate(_engine)
    _SessionLocal = sessionmaker(bind=_engine, expire_on_commit=False)
    return _engine


def table_columns(engine: Engine, table: str) -> set[str] | None:
    """Column names of a table, or None if it doesn't exist (a zero-row SELECT)."""
    try:
        with engine.connect() as conn:
            return set(conn.execute(text(f"SELECT * FROM {table} LIMIT 0")).keys())
    except Exception:
        return None


def _missing_columns(engine: Engine) -> list[str]:
    """'table.column' a model has and an existing table lacks (what _add_missing_columns adds)."""
    out = []
    for tbl in Base.metadata.sorted_tables:
        have = table_columns(engine, tbl.name)
        if have is None:
            out.append(tbl.name)
            continue
        out += [f"{tbl.name}.{c.name}" for c in tbl.columns if c.name not in have]
    return out


def _add_missing_columns(engine: Engine) -> list[str]:
    """create_all() never alters an existing table, so a nullable column added to a
    model later would make every SELECT of that model fail on an older database.
    Add any such column (NULL for existing rows). Returns 'table.column' added."""
    added = []
    for tbl in Base.metadata.sorted_tables:
        have = table_columns(engine, tbl.name)
        if have is None:
            continue
        for col in tbl.columns:
            if col.name in have or col.primary_key or not col.nullable:
                continue
            ddl = col.type.compile(dialect=engine.dialect)
            try:
                with engine.begin() as conn:
                    conn.execute(text(f"ALTER TABLE {tbl.name} ADD COLUMN {col.name} {ddl}"))
                added.append(f"{tbl.name}.{col.name}")
            except Exception as e:   # leave the DB as it was; the SELECT will say why
                import logging
                logging.getLogger("fourier").warning(
                    "could not add column %s.%s: %s", tbl.name, col.name, e)
    return added


def get_session() -> Session:
    """Get a new session. Caller is responsible for closing."""
    if _SessionLocal is None:
        init_db(_PATH)
    return _SessionLocal()  # type: ignore[misc]


@contextmanager
def session_scope() -> Generator[Session, None, None]:
    """Context manager for a transactional session."""
    session = get_session()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


# Tables that hold a row per sample (by sample_id), deleted with it: the ones with a foreign
# key first, then the derived ones (the missing marks, the resolution). A table an older home
# holds and no model declares any more (pack_items) goes first: its foreign key would stop
# the delete.
_OLDER_TABLES = ("pack_items",)
_SAMPLE_TABLES = ("sononym_meta", "sample_features", "missing_files", "sample_resolution")


def delete_samples(session: Session, ids) -> int:
    """Remove these samples and every row that refers to them, in one transaction. Returns
    the samples removed."""
    ids = sorted({int(i) for i in ids})
    if not ids:
        return 0
    bind = session.get_bind()
    tables = (*_OLDER_TABLES, *_SAMPLE_TABLES)
    have = {t for t in tables if table_columns(bind, t) is not None}  # type: ignore[arg-type]

    def chunks():
        for i in range(0, len(ids), 500):
            yield ", ".join(str(x) for x in ids[i:i + 500])

    for table in tables:
        if table in have:
            for chunk in chunks():
                session.execute(text(f"DELETE FROM {table} WHERE sample_id IN ({chunk})"))
    n = 0
    for chunk in chunks():
        n += session.execute(text(f"SELECT COUNT(*) FROM samples WHERE id IN ({chunk})")).scalar() or 0
        session.execute(text(f"DELETE FROM samples WHERE id IN ({chunk})"))
    session.commit()
    return n

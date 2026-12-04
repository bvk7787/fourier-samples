"""Tests for db.session and db.models: the SQLite database, and a DuckDB home stopping."""

import os
import tempfile
from pathlib import Path

from sqlalchemy.orm import Session

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_engine(suffix: str):
    """Create a fresh engine backed by a temp file."""
    folder = tempfile.mkdtemp()
    tmp = os.path.join(folder, "t" + suffix)
    from fourier.db import session as sess
    # Reset module-level singletons so each test gets a clean engine
    sess._engine = None
    sess._SessionLocal = None
    engine = sess.init_db(tmp)
    yield engine, tmp
    sess._engine = None
    sess._SessionLocal = None
    import shutil
    shutil.rmtree(folder, ignore_errors=True)


# ---------------------------------------------------------------------------
# get_db_path, and a home an older version gave a DuckDB database
# ---------------------------------------------------------------------------

def test_a_new_home_gets_sqlite(tmp_path, monkeypatch):
    from fourier.db import session as sess
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.delenv("FOURIER_HOME", raising=False)
    p = sess.get_db_path()
    assert p == tmp_path / ".fourier" / "library.db"
    sess.use_db(None)
    try:
        assert sess.get_engine().dialect.name == "sqlite"
        assert p.read_bytes()[:15] == b"SQLite format 3"
    finally:
        sess.get_engine().dispose()
        sess.use_db(None)


def _duckdb_file(path: Path) -> Path:
    """A DuckDB database file, as an older version made a home's library.duckdb."""
    import duckdb
    path.parent.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(path))
    con.execute("CREATE TABLE samples (id INTEGER)")
    con.close()
    return path


def test_a_duckdb_home_stops_with_one_line_and_is_left_alone(tmp_path, monkeypatch):
    """An older home's library.duckdb (and a DuckDB file under any name, given with --db) stops
    the command with one line: DuckDB, what to do, the path. Nothing converts or changes it."""
    from click.testing import CliRunner

    from fourier.cli import main
    monkeypatch.setenv("FOURIER_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("FOURIER_CONFIG", "none")
    from fourier.db import session
    try:
        for db, args in ((tmp_path / "home" / "library.duckdb", []),
                         (tmp_path / "other" / "library.db", ["--db", str(tmp_path / "other" / "library.db")])):
            _duckdb_file(db)
            before = db.read_bytes()
            r = CliRunner().invoke(main, [*args, "tools", "db-stats"], terminal_width=400)
            lines = [ln for ln in r.output.splitlines() if ln.strip()]
            assert r.exit_code == 2, r.output
            assert lines == [f"fourier tools db-stats stopped: the database at {db} is DuckDB, which "
                             f"Fourier no longer reads. Move it aside and run `fourier build` to rebuild "
                             f"it from Sononym, which analyzes the library again (as long as a first build)."]
            assert db.read_bytes() == before
            assert sorted(p.name for p in db.parent.iterdir()) == [db.name]
    finally:
        session.use_db(None)        # (--db sets the session's path; the next test opens its own)


# ---------------------------------------------------------------------------
# SQLite engine smoke test
# ---------------------------------------------------------------------------

def test_sqlite_engine_creates_tables():
    for engine, tmp in _make_engine(".db"):
        from sqlalchemy import inspect as sa_inspect
        tables = sa_inspect(engine).get_table_names()
        for expected in ("samples", "sononym_meta", "sample_features", "missing_files"):
            assert expected in tables, f"Missing table: {expected}"
        for gone in ("device_profiles", "packs", "pack_items"):        # no model declares them
            assert gone not in tables, f"Unused table created: {gone}"


def test_sqlite_insert_and_autoincrement():
    for engine, tmp in _make_engine(".db"):
        from fourier.db.models import Sample
        with Session(engine) as s:
            s.add(Sample(path="/tmp/a.wav", filename="a.wav", is_favorite=False, is_hidden=False))
            s.add(Sample(path="/tmp/b.wav", filename="b.wav", is_favorite=False, is_hidden=False))
            s.commit()
        with Session(engine) as s:
            rows = s.query(Sample).order_by(Sample.id).all()
            assert len(rows) == 2
            assert rows[0].id == 1
            assert rows[1].id == 2


# ---------------------------------------------------------------------------
# JSONText round-trip
# ---------------------------------------------------------------------------

def test_jsontext_list_roundtrip():
    for engine, tmp in _make_engine(".db"):
        from fourier.db.models import Sample, SononymMeta
        with Session(engine) as s:
            sample = Sample(path="/tmp/x.wav", filename="x.wav", is_favorite=False, is_hidden=False)
            s.add(sample)
            s.flush()
            meta = SononymMeta(
                sample_id=sample.id,
                classes=["OneShot"],
                categories=["Perc Kicks"],
                class_strengths=[0.95],
                category_strengths=[0.88],
            )
            s.add(meta)
            s.commit()

        with Session(engine) as s:
            meta = s.query(SononymMeta).first()
            assert meta.classes == ["OneShot"]
            assert meta.categories == ["Perc Kicks"]
            assert abs(meta.class_strengths[0] - 0.95) < 1e-6
            assert abs(meta.category_strengths[0] - 0.88) < 1e-6


def test_jsontext_none_roundtrip():
    for engine, tmp in _make_engine(".db"):
        from fourier.db.models import Sample, SononymMeta
        with Session(engine) as s:
            sample = Sample(path="/tmp/y.wav", filename="y.wav", is_favorite=False, is_hidden=False)
            s.add(sample)
            s.flush()
            meta = SononymMeta(sample_id=sample.id)
            s.add(meta)
            s.commit()
        with Session(engine) as s:
            meta = s.query(SononymMeta).first()
            assert meta.classes is None
            assert meta.categories is None


# ---------------------------------------------------------------------------
# _table_cols helper
# ---------------------------------------------------------------------------

def test_table_cols(tmp_path):
    from fourier.db import session as sess
    tmp = str(tmp_path / "t.db")
    sess._engine = None
    sess._SessionLocal = None
    sess.init_db(tmp)
    from fourier.cli._app import _table_cols
    cols = _table_cols("samples")
    assert "id" in cols
    assert "path" in cols
    assert "filename" in cols
    assert "is_favorite" in cols
    sess._engine = None
    sess._SessionLocal = None


# ---------------------------------------------------------------------------
# get_engine lazy-init
# ---------------------------------------------------------------------------

def test_get_engine_lazy_init(tmp_path, monkeypatch):
    from fourier.db import session as sess
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    sess._engine = None
    sess._SessionLocal = None
    engine = sess.get_engine()
    assert engine is not None
    assert engine.dialect.name == "sqlite"
    sess._engine = None
    sess._SessionLocal = None


def test_a_read_only_open_changes_nothing(tmp_path):
    """build --dry-run opens the database read-only: no write, not even its modification
    time; a database that's new or behind this code's schema opens as usual."""
    import os
    import time

    from sqlalchemy import text

    from fourier.db import session as S
    db = tmp_path / "lib.db"
    S.use_db(db)
    assert not S.read_only()                      # not there yet: opens as usual
    from fourier.db.models import Sample
    with S.session_scope() as s:
        s.add(Sample(path="/l/a.wav", filename="a.wav"))
    S.get_engine().dispose()
    S.use_db(db)
    before = os.stat(db).st_mtime_ns
    time.sleep(0.05)
    assert S.read_only() and S.peek("SELECT COUNT(*) FROM samples") == 1
    with S.session_scope() as s:
        assert s.execute(text("SELECT COUNT(*) FROM samples")).scalar() == 1 and S.is_read_only()
    S.get_engine().dispose()
    assert os.stat(db).st_mtime_ns == before
    S.use_db(None)
    assert not S.is_read_only()

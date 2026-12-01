"""The schema version (fourier/db/migrations.py): a new database starts at version 3, a later
migration runs once, and a database older than version 3 stops with one line."""
import pytest
from click.testing import CliRunner
from sqlalchemy import URL, create_engine, text

from fourier.db import migrations as M
from fourier.db import session as S


@pytest.fixture
def fresh(monkeypatch, tmp_path):
    monkeypatch.setenv("FOURIER_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("FOURIER_CONFIG", "none")
    S.use_db(None)
    yield
    if S._engine is not None:
        S._engine.dispose()
    S.use_db(None)


def test_a_new_database_is_at_the_latest_version(tmp_path, fresh):
    e = S.init_db(tmp_path / "a.db")
    assert M.current(e) == M.LATEST == M.BASE == 3
    assert M.migrate(e) == []


def test_a_later_migration_runs_once(tmp_path, fresh, monkeypatch):
    e = S.init_db(tmp_path / "lib.db")
    ran = []

    def add_table(conn):
        ran.append(1)
        conn.execute(text("CREATE TABLE extra (x INTEGER)"))
    monkeypatch.setattr(M, "MIGRATIONS", (M.Migration(M.BASE + 1, "extra", add_table),))
    assert M.migrate(e) == [M.BASE + 1] and ran == [1]
    assert M.migrate(e) == [] and ran == [1] and M.current(e) == M.BASE + 1
    with e.connect() as c:
        assert c.execute(text("SELECT COUNT(*) FROM extra")).scalar() == 0


def _older(path, version):
    """A database an older Fourier made: its samples table, at version (None: before
    schema_version existed)."""
    e = create_engine(URL.create("sqlite", database=str(path)))
    with e.begin() as c:
        c.execute(text("CREATE TABLE samples (id INTEGER PRIMARY KEY, path TEXT, file_hash TEXT)"))
        c.execute(text("INSERT INTO samples VALUES (1, '/l/a.wav', 'abababababababab')"))
        if version is not None:
            c.execute(text("CREATE TABLE schema_version (version INTEGER NOT NULL, applied_at TEXT NOT NULL)"))
            c.execute(text("INSERT INTO schema_version VALUES (:v, 'then')"), {"v": version})
    e.dispose()


@pytest.mark.parametrize("version", [2, 1, None])
def test_an_older_database_stops_with_one_line_and_is_left_alone(tmp_path, fresh, version):
    from fourier.cli import main
    db = tmp_path / "home" / "library.db"
    db.parent.mkdir(parents=True)
    _older(db, version)
    before = db.read_bytes()
    r = CliRunner().invoke(main, ["tools", "db-stats"], terminal_width=400)
    lines = [ln for ln in r.output.splitlines() if ln.strip()]
    assert r.exit_code == 2, r.output
    assert lines == [f"fourier tools db-stats stopped: the database at {db} is from an older Fourier "
                     f"(schema v{version or 0}), which this version doesn't migrate; move it aside "
                     f"and run `fourier build` to rebuild it (as long as a first build)."]
    assert db.read_bytes() == before

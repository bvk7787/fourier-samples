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


def _version_3_home(path):
    """A home an earlier version analyzed, at schema 3: sample_features with the columns the
    model no longer declares (MFCCs, the key, the folded tempo, the derived step's others),
    and a pack_items table whose foreign key points at samples."""
    e = create_engine(URL.create("sqlite", database=str(path)))
    with e.begin() as c:
        c.execute(text("CREATE TABLE schema_version (version INTEGER NOT NULL, applied_at TEXT NOT NULL)"))
        c.execute(text("INSERT INTO schema_version VALUES (3, 'then')"))
        c.execute(text("CREATE TABLE samples (id INTEGER PRIMARY KEY, path TEXT NOT NULL UNIQUE, "
                       "filename TEXT NOT NULL, rel_path TEXT, duration_s REAL)"))
        c.execute(text("CREATE TABLE sononym_meta (id INTEGER PRIMARY KEY, sample_id INTEGER NOT NULL "
                       "UNIQUE REFERENCES samples(id), classes TEXT, bpm REAL)"))
        c.execute(text("CREATE TABLE sample_features (id INTEGER PRIMARY KEY, sample_id INTEGER NOT NULL "
                       "UNIQUE REFERENCES samples(id), computed_at DATETIME, derived_computed_at DATETIME, "
                       "mfcc_mean TEXT, transient_score REAL, sononym_bpm_folded REAL, detected_key TEXT, "
                       "key_confidence REAL, clap_embedding BLOB, events_computed_at DATETIME, "
                       "clip_rule INTEGER)"))
        c.execute(text("CREATE TABLE pack_items (id INTEGER PRIMARY KEY, pack_id INTEGER, "
                       "sample_id INTEGER NOT NULL REFERENCES samples(id))"))
        for i in (1, 2, 3):
            c.execute(text("INSERT INTO samples (id, path, filename, duration_s) VALUES "
                           "(:i, :p, :f, 0.5)"), {"i": i, "p": f"/l/Acme/Kick {i}.wav", "f": f"Kick {i}.wav"})
            c.execute(text("INSERT INTO sononym_meta (sample_id, classes) VALUES (:i, '[\"OneShot\"]')"),
                      {"i": i})
        # 1 and 2: analyzed (the librosa step sets mfcc_mean and computed_at together); 3: not
        c.execute(text("INSERT INTO sample_features (sample_id, computed_at, derived_computed_at, "
                       "mfcc_mean, detected_key, key_confidence) VALUES "
                       "(1, '2026-10-01 10:00:00', '2026-10-01 10:00:00', '[1.0]', 'A minor', 0.8), "
                       "(2, '2026-10-01 10:00:00', '2026-10-01 10:00:00', '[2.0]', NULL, 0.2), "
                       "(3, NULL, '2026-10-01 10:00:00', NULL, NULL, NULL)"))
        c.execute(text("INSERT INTO pack_items (pack_id, sample_id) VALUES (1, 1)"))
    e.dispose()


def test_an_analyzed_home_is_analyzed_after_the_update(tmp_path, fresh):
    """The librosa step's done mark is computed_at, which it always set with mfcc_mean: a home
    an earlier version analyzed stays at schema 3 with nothing to analyze again, the columns no
    model declares keep their values, and a sample with a pack_items row still deletes."""
    from fourier.cli.doctor import pending_analysis
    db = tmp_path / "library.db"
    _version_3_home(db)
    e = S.init_db(db)
    assert M.current(e) == 3
    with e.connect() as c:
        kept = c.execute(text("SELECT detected_key, mfcc_mean FROM sample_features WHERE sample_id = 1")).one()
    assert tuple(kept) == ("A minor", "[1.0]")
    with S.session_scope() as s:
        left = pending_analysis(s)
        assert left["librosa"] == 1 and left["derived"] == 0, left
        assert S.delete_samples(s, [1]) == 1
    with e.connect() as c:
        assert c.execute(text("SELECT COUNT(*) FROM pack_items")).scalar() == 0

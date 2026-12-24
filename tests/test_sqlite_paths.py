"""A home or a Sononym or Live database in a folder whose name has a space, #, ?, %41 or a
non-ASCII letter: every SQLite open finds the file by its real name (paths.sqlite_uri)."""
import os
import sqlite3
from pathlib import Path

import pytest
from sqlalchemy import text

from fourier.db import session as S

NAMES = ["my home", "a#b", "what?", "x%41y", "Zorbl café"]


@pytest.fixture(params=NAMES)
def folder(request, tmp_path):
    """tmp_path/<an awkward name>/, the only thing in tmp_path."""
    d = tmp_path / request.param
    d.mkdir()
    return d


@pytest.fixture
def fresh():
    S.use_db(None)
    S._engine = S._SessionLocal = None
    yield
    if S._engine is not None:
        S._engine.dispose()
    S.use_db(None)


def _only(tmp_path: Path, folder: Path, *names: str) -> None:
    """tmp_path holds folder and nothing else; folder holds names (and SQLite's -wal and -shm)."""
    assert os.listdir(tmp_path) == [folder.name]
    left = {n for n in os.listdir(folder) if not n.endswith(("-wal", "-shm", "-journal"))}
    assert left == set(names)


def _count_samples(_):
    with S.session_scope() as s:
        return s.execute(text("SELECT count(*) FROM samples")).scalar()


def test_the_uri_quotes_what_sqlite_would_read_as_syntax():
    from fourier.paths import sqlite_uri
    uri = sqlite_uri("/Acme/what?/a#b/x%41y/café 1.db", mode="ro")
    assert uri == "file:///Acme/what%3F/a%23b/x%2541y/caf%C3%A9%201.db?mode=ro"


def test_the_home_database_lands_in_the_home_and_opens_read_only(folder, tmp_path, monkeypatch, fresh):
    monkeypatch.setenv("FOURIER_HOME", str(folder))
    from fourier.db.models import Sample
    with S.session_scope() as s:
        s.add(Sample(path="/l/Acme/Kick 1.wav", filename="Kick 1.wav"))
    S.get_engine().dispose()
    _only(tmp_path, folder, "library.db")
    assert S.db_path_in_use() == folder / "library.db"

    S.use_db(None)
    before = os.stat(folder / "library.db").st_mtime_ns
    assert S.read_only()
    assert S.peek("SELECT COUNT(*) FROM samples") == 1
    assert _count_samples(0) == 1 and S.is_read_only()
    assert S.db_path_in_use() == folder / "library.db"
    with pytest.raises(Exception, match="readonly"), S.session_scope() as s:
        s.execute(text("DELETE FROM samples"))
    S.get_engine().dispose()
    assert os.stat(folder / "library.db").st_mtime_ns == before
    _only(tmp_path, folder, "library.db")


@pytest.mark.parametrize("dry_run", [False, True])
def test_two_workers_read_the_home_database(folder, tmp_path, monkeypatch, fresh, dry_run):
    """build -j 2: the path the build hands its workers (get_engine().url.database) opens in
    each, beside a parent that writes or one already read-only (that engine's URL used to
    hold its file: URI, so a worker looked for a file named "file:...")."""
    from fourier.platforms import process_pool
    monkeypatch.setenv("FOURIER_HOME", str(folder))
    from fourier.db.models import Sample
    with S.session_scope() as s:
        s.add(Sample(path="/l/Acme/Kick 1.wav", filename="Kick 1.wav"))
    S.get_engine().dispose()
    S.use_db(None)
    if dry_run:
        assert S.read_only()
    dbp = S.get_engine().url.database
    assert Path(dbp) == folder / "library.db"
    with S.shared_with_workers(dbp), process_pool(2, S.open_in_worker, (dbp,)) as ex:
        assert list(ex.map(_count_samples, [0, 1])) == [1, 1]
    assert S.is_read_only() == dry_run
    _only(tmp_path, folder, "library.db")


def _sononym_db(path: Path) -> None:
    con = sqlite3.connect(path)
    con.execute("CREATE TABLE assets (id INTEGER PRIMARY KEY, path TEXT)")
    con.execute("INSERT INTO assets (path) VALUES ('Acme/Kick 1.wav')")
    con.commit()
    con.close()


def test_the_sononym_reader_opens_its_database_read_only(folder, tmp_path):
    from fourier.ingest.sononym import SononymReader
    db = folder / "sononym.db"
    _sononym_db(db)
    r = SononymReader(db, library_root=folder)
    assert r.db_format == "sqlite" and r.count() == 1
    con = r._connect_sqlite()
    try:
        con.execute("PRAGMA query_only = OFF")        # so the refusal below is mode=ro's
        with pytest.raises(sqlite3.OperationalError, match="readonly"):
            con.execute("INSERT INTO assets (path) VALUES ('Acme/Kick 2.wav')")
    finally:
        con.close()
    _only(tmp_path, folder, "sononym.db")


def _live_db(path: Path) -> None:
    """Live's index: /Acme/Kick 1.wav tagged Kick (a keyword is a files row too)."""
    con = sqlite3.connect(path)
    con.execute("CREATE TABLE files (file_id INTEGER PRIMARY KEY, name TEXT, parent_id INTEGER)")
    con.execute("CREATE TABLE keywords (file_id INTEGER, keyw_id INTEGER, is_auto INTEGER)")
    con.executemany("INSERT INTO files VALUES (?, ?, ?)",
                    [(1, "", None), (2, "Acme", 1), (3, "Kick 1.wav", 2), (4, "Kick", None)])
    con.execute("INSERT INTO keywords VALUES (3, 4, 1)")
    con.commit()
    con.close()


def test_the_scan_names_the_packs_live_hasnt_analyzed(tmp_path, monkeypatch):
    from fourier.db import session as sess
    from fourier.db.models import Sample
    from fourier.ingest import ableton_tags as A
    monkeypatch.setattr(sess, "_engine", None)
    monkeypatch.setattr(sess, "_SessionLocal", None)
    sess.init_db(tmp_path / "library.db")
    files = ([f"Acme/Seen/Kick {i}.wav" for i in range(20)] + [f"Acme/New/Loops/Zorbl {i}.wav" for i in range(30)]
             + [f"Qzv/Few/Hat {i}.wav" for i in range(5)] + [f"Qzv/Midi/Riff {i}.mid" for i in range(40)])
    root = "/lib/SampleLibrary"
    seen = {f"{root}/{f}": ["Kick"] for f in files if "/Seen/" in f or f.endswith("Zorbl 7.wav")}
    monkeypatch.setattr(A, "read_ableton_tags", lambda *a, **k: (seen, {}, {}))
    monkeypatch.setattr(A, "library_rel", lambda p: p.removeprefix(root + "/"))
    said: list = []
    try:
        with sess.session_scope() as s:
            for i, f in enumerate(files, 1):
                s.add(Sample(id=i, path=f"{root}/{f}", rel_path=f, filename=f.split("/")[-1]))
            s.flush()
            assert A.import_ableton_tags(s, log=said.append)["unseen"] == 29
            warned = [m for m in said if m.startswith("WARN ")]
            assert len(warned) == 1 and "29 files in Acme/New:" in warned[0] and "--only ableton" in warned[0]
            seen.update({f"{root}/{f}": ["Drum Loop"] for f in files})
            said.clear()
            assert A.import_ableton_tags(s, log=said.append)["unseen"] == 0
            assert not any(m.startswith("WARN ") for m in said)
    finally:
        sess._engine.dispose()


def test_the_live_reader_opens_its_database_immutable(folder, tmp_path):
    """Read while Live holds a write lock on it: an immutable open takes no lock, so it reads."""
    from fourier.ingest.ableton_tags import read_ableton_tags
    db = folder / "Live-files-1.db"
    _live_db(db)
    live = sqlite3.connect(db, isolation_level=None)
    live.execute("BEGIN EXCLUSIVE")
    try:
        by_abspath, _, stems = read_ableton_tags(str(db))
    finally:
        live.execute("ROLLBACK")
        live.close()
    assert by_abspath == {"/Acme/Kick 1.wav": ["Kick"]} and stems == {"Kick 1": ["Kick"]}
    _only(tmp_path, folder, "Live-files-1.db")

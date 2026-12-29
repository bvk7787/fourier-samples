"""A file's identity is every byte of it (ingest/importer.py): files that start alike are two
files, a rating covers only its own file's bytes, a file whose bytes change at its path is
read and analyzed again (one only touched isn't), and a database from before keeps its
analysis and is told apart where its first 8 KB collide. Each scan is Sononym's sync of a
stand-in Sononym database listing the library's files as they are now (_scan). Invented
names only."""
from __future__ import annotations

import os
import shutil
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from sqlalchemy import URL, create_engine, text

from fourier import places
from fourier.db import migrations as M
from fourier.db import session as S
from fourier.db.models import Sample, SampleFeatures, SononymMeta
from fourier.ingest import importer as IMP
from fourier.metadata import providers as P
from fourier.synthlib import write_sononym_db

SR = 44100


def _hit(p: Path, freq: float, seconds=1.0, lead=0.25, tail=None):
    """lead seconds of digital silence, then a tone: two of these share their first 8 KB.
    tail: (seconds from the end, another frequency there)."""
    p.parent.mkdir(parents=True, exist_ok=True)
    t = np.arange(int(seconds * SR)) / SR
    y = 0.5 * np.sin(2 * np.pi * freq * t)
    if tail:
        k = int(tail[0] * SR)
        y[-k:] = 0.5 * np.sin(2 * np.pi * tail[1] * t[-k:])
    y[:int(lead * SR)] = 0.0
    sf.write(str(p), y.astype("float32"), SR, subtype="PCM_16")
    return p


@pytest.fixture
def lib(tmp_path, monkeypatch):
    """A library folder and a fresh database."""
    root = tmp_path / "SampleLibrary"
    root.mkdir()
    monkeypatch.setenv("FOURIER_LIBRARY", str(root))
    monkeypatch.setenv("FOURIER_CURATED_DIR", str(tmp_path / "out" / "FourierCurated"))
    places.reset()
    S._engine = S._SessionLocal = None
    P.forget()
    S.init_db(tmp_path / "t.db")
    yield root
    if S._engine is not None:
        S._engine.dispose()
    S._engine = S._SessionLocal = None
    places.reset()


def _scan(tmp_path, lib) -> dict:
    """Sononym rescans the library: its database lists every file under lib with the size,
    time and length it has now, and the sync reads it."""
    rels = sorted(p.relative_to(lib).as_posix() for p in lib.rglob("*.wav"))
    db = tmp_path / "sononym.db"
    if db.exists():
        db.unlink()
    write_sononym_db(db, lib, rels)
    return IMP.sync_from_sononym(sononym_db=db, library_root=lib)


def _facts(tmp_path):
    with S.session_scope() as s:
        res = s.execute(text("SELECT * FROM samples"))
        keys = list(res.keys())
        rows = [dict(zip(keys, r)) for r in res]
    return {Path(r["path"]).name: dict(id=r["id"], hash=r["file_hash"], size=r["file_size_bytes"], dur=r["duration_s"],
                                       quick=r.get("quick_hash"), mtime=r.get("file_mtime_ns")) for r in rows}


def _start_alike(lib):
    a = _hit(lib / "Acme" / "Claps" / "Qzv Clap A.wav", 1200.0)
    _hit(lib / "Acme" / "Claps" / "Qzv Clap B.wav", 1700.0)                      # same length, same lead
    (lib / "Acme" / "Copies").mkdir()
    shutil.copyfile(a, lib / "Acme" / "Copies" / "Qzv Clap A.wav")
    b = a.read_bytes()
    (lib / "Acme" / "Cut").mkdir()
    (lib / "Acme" / "Cut" / "Qzv Clap A half.wav").write_bytes(b[:len(b) // 2])  # a cut-off download
    _hit(lib / "Acme" / "Loops" / "Qzv Loop.wav", 300.0, seconds=2.0, lead=0.0)
    _hit(lib / "Acme" / "Loops" / "Qzv Loop Fill.wav", 300.0, seconds=2.0, lead=0.0, tail=(0.5, 450.0))


def test_files_that_start_alike_are_two_files(lib, tmp_path):
    _start_alike(lib)
    _scan(tmp_path, lib)
    f = _facts(tmp_path)
    a, b, half = f["Qzv Clap A.wav"], f["Qzv Clap B.wav"], f["Qzv Clap A half.wav"]
    assert len({a["hash"], b["hash"], half["hash"]}) == 3              # three files
    assert a["quick"] == b["quick"] == half["quick"]                   # the first 8 KB alike
    assert f["Qzv Loop.wav"]["hash"] != f["Qzv Loop Fill.wav"]["hash"]
    with S.session_scope() as s:
        copies = s.execute(text("SELECT file_hash FROM samples WHERE filename = 'Qzv Clap A.wav'")).all()
    assert len(copies) == 2 and copies[0] == copies[1]                 # a byte copy is the same file


def test_a_rating_covers_only_its_own_files_bytes(lib, tmp_path):
    """A Drop reaches the same recording's byte copy (Reach._same, by hash), never a file
    that only starts like it."""
    from fourier.packs.identity import Reach
    _start_alike(lib)
    _scan(tmp_path, lib)
    with S.session_scope() as s:
        rows = {r.path: r for r in s.query(Sample).all()}
    a = str(lib / "Acme" / "Claps" / "Qzv Clap A.wav")
    reach = Reach(drops={a}, facts={a: (rows[a].file_hash, rows[a].duration_s)})
    b, copy = str(lib / "Acme" / "Claps" / "Qzv Clap B.wav"), str(lib / "Acme" / "Copies" / "Qzv Clap A.wav")
    assert reach.dropped(b, rows[b].file_hash, rows[b].duration_s) is None
    assert reach.dropped(copy, rows[copy].file_hash, rows[copy].duration_s) == a


def _analyzed(sid):
    """A stand-in for what the analysis wrote of a sample (its features). Sononym's labels
    come with the sync."""
    with S.session_scope() as s:
        s.add(SampleFeatures(sample_id=sid, tempo_bpm=120.0, clap_model="m"))


def _analysis(sid):
    with S.session_scope() as s:
        return (s.query(SampleFeatures).filter_by(sample_id=sid).count(),
                s.query(SononymMeta).filter_by(sample_id=sid).count())


def test_a_file_changed_at_its_path_is_analyzed_again(lib, tmp_path):
    p = _hit(lib / "Acme" / "Kicks" / "Qzv Kick 03.wav", 60.0, seconds=0.5)
    _scan(tmp_path, lib)
    sid = _facts(tmp_path)["Qzv Kick 03.wav"]["id"]
    _analyzed(sid)
    old = _facts(tmp_path)["Qzv Kick 03.wav"]
    _hit(p, 440.0, seconds=3.0, lead=0.0)                               # a pad now, at the same path
    _bump(p, 2)
    got = _scan(tmp_path, lib)
    new = _facts(tmp_path)["Qzv Kick 03.wav"]
    assert got.get("changed") == 1 and new["id"] == sid
    assert new["dur"] == pytest.approx(3.0) and new["hash"] != old["hash"] and new["size"] != old["size"]
    assert _analysis(sid) == (0, 1)                                    # redone; Sononym's row stays


def test_a_same_size_edit_after_the_first_8_kb_is_seen(lib, tmp_path):
    p = _hit(lib / "Acme" / "Loops" / "Qzv Loop.wav", 300.0, seconds=2.0)
    _scan(tmp_path, lib)
    sid = _facts(tmp_path)["Qzv Loop.wav"]["id"]
    _analyzed(sid)
    _hit(p, 300.0, seconds=2.0, tail=(0.5, 450.0))                     # its last half second edited
    os.utime(p, ns=(os.stat(p).st_atime_ns, os.stat(p).st_mtime_ns + 2_000_000_000))
    assert _scan(tmp_path, lib).get("changed") == 1 and _analysis(sid)[0] == 0


def test_a_file_only_touched_keeps_its_analysis(lib, tmp_path):
    p = _hit(lib / "Acme" / "Kicks" / "Qzv Kick 04.wav", 60.0, seconds=0.5)
    _scan(tmp_path, lib)
    sid = _facts(tmp_path)["Qzv Kick 04.wav"]["id"]
    _analyzed(sid)
    st = os.stat(p)
    os.utime(p, ns=(st.st_atime_ns, st.st_mtime_ns + 5_000_000_000))  # a copy that kept no times
    got = _scan(tmp_path, lib)
    assert not got.get("changed") and _analysis(sid) == (1, 1)
    assert _facts(tmp_path)["Qzv Kick 04.wav"]["mtime"] == st.st_mtime_ns + 5_000_000_000


def test_a_database_from_before_keeps_its_analysis_and_tells_files_apart(lib, tmp_path):
    """Rows scanned before schema 3 hold the quick hash and no file time: the next scan reads
    no file for them but those whose first 8 KB another file shares, and redoes no analysis."""
    _start_alike(lib)
    _hit(lib / "Acme" / "Pads" / "Qzv Pad.wav", 500.0, lead=0.0)          # no other starts like it
    _scan(tmp_path, lib)
    with S.session_scope() as s:                                          # as migration 3 left them
        s.execute(text("UPDATE samples SET file_hash = quick_hash, file_mtime_ns = NULL"))
    for f in _facts(tmp_path).values():
        _analyzed(f["id"])
    got = _scan(tmp_path, lib)
    f = _facts(tmp_path)
    assert not got.get("changed") and got.get("read_in_full") == 6      # the claps and the loops, not the pad
    assert f["Qzv Clap A.wav"]["hash"] != f["Qzv Clap B.wav"]["hash"] != f["Qzv Clap A half.wav"]["hash"]
    assert all(_analysis(x["id"])[0] == 1 for x in f.values())


# --- rows from before schema 3, rows an older version writes, and Sononym mode ---------------

def _from_before(names=None):
    """Rows as migration 3 left a database scanned before it: file_hash is the quick hash,
    no file time."""
    where = "" if names is None else " WHERE filename IN (%s)" % ", ".join(f"'{n}'" for n in names)
    with S.session_scope() as s:
        s.execute(text("UPDATE samples SET file_hash = quick_hash, file_mtime_ns = NULL" + where))


def _bump(p: Path, seconds=5):
    st = os.stat(p)
    os.utime(p, ns=(st.st_atime_ns, st.st_mtime_ns + seconds * 1_000_000_000))


def _edit_tail(p: Path):
    """Its last 0.3 s silenced in place: the same size and the same first 8 KB."""
    b = bytearray(p.read_bytes())
    k = int(0.3 * SR) * 2
    b[-k:] = bytes(k)
    p.write_bytes(bytes(b))


def test_a_same_size_edit_on_a_row_from_before_is_seen(lib, tmp_path):
    """A row from before has no content hash to compare: a moved time with the same size and
    first 8 KB counts as a change (an edit past the first 8 KB can't be told from a touch),
    so the analysis is redone."""
    p = _hit(lib / "Acme" / "Kicks" / "Qzv Kick 06.wav", 60.0, seconds=1.0, lead=0.0)
    q = _hit(lib / "Acme" / "Kicks" / "Qzv Kick 07.wav", 70.0, seconds=1.0, lead=0.0)
    _scan(tmp_path, lib)
    _from_before()
    ids = {n: f["id"] for n, f in _facts(tmp_path).items()}
    for sid in ids.values():
        _analyzed(sid)
    got = _scan(tmp_path, lib)                                      # the first scan after the upgrade
    assert not got.get("changed") and not got.get("read_in_full")
    _edit_tail(p)
    _bump(p)
    _bump(q)                                                            # only touched
    got = _scan(tmp_path, lib)
    f = _facts(tmp_path)
    assert got.get("changed") == 2
    assert _analysis(ids["Qzv Kick 06.wav"])[0] == 0 and _analysis(ids["Qzv Kick 07.wav"])[0] == 0
    assert f["Qzv Kick 06.wav"]["hash"] != f["Qzv Kick 06.wav"]["quick"]  # exact from here
    _bump(q)                                                            # touched again: now it can tell
    with S.session_scope() as s:
        s.add(SampleFeatures(sample_id=ids["Qzv Kick 07.wav"], tempo_bpm=120.0))
    assert not _scan(tmp_path, lib).get("changed") and _analysis(ids["Qzv Kick 07.wav"])[0] == 1


def test_a_stored_size_that_isnt_the_files_keeps_the_analysis(lib, tmp_path):
    """A row from before with no size, or another source's size, and the same bytes keeps its
    analysis (the header says the same length) and takes the file's size; a file whose length
    really changed is analyzed again."""
    a = _hit(lib / "Acme" / "Hats" / "Qzv Hat Null.wav", 5000.0, lead=0.0)
    b = _hit(lib / "Acme" / "Hats" / "Qzv Hat Wrong.wav", 6000.0, lead=0.0)
    c = _hit(lib / "Acme" / "Hats" / "Qzv Hat Cut.wav", 7000.0, seconds=2.0, lead=0.0)
    whole = c.read_bytes()
    c.write_bytes(whole[:len(whole) // 2])                              # a cut-off download
    _scan(tmp_path, lib)
    _from_before()
    with S.session_scope() as s:
        s.execute(text("UPDATE samples SET file_size_bytes = NULL WHERE filename = 'Qzv Hat Null.wav'"))
        s.execute(text("UPDATE samples SET file_size_bytes = file_size_bytes + 1 "
                       "WHERE filename = 'Qzv Hat Wrong.wav'"))
    ids = {n: f["id"] for n, f in _facts(tmp_path).items()}
    for sid in ids.values():
        _analyzed(sid)
    c.write_bytes(whole)                                                # ... downloaded in full since
    for x in (a, b, c):                                                 # Sononym sees their times move
        _bump(x, 2)
    got = _scan(tmp_path, lib)
    f = _facts(tmp_path)
    assert got.get("changed") == 1 and _analysis(ids["Qzv Hat Cut.wav"])[0] == 0
    assert f["Qzv Hat Cut.wav"]["dur"] == pytest.approx(2.0)
    for n, p in (("Qzv Hat Null.wav", a), ("Qzv Hat Wrong.wav", b)):
        assert _analysis(ids[n])[0] == 1
        assert f[n]["size"] == p.stat().st_size and f[n]["mtime"] is not None


def test_rows_an_older_version_wrote_are_read_in_full_and_keep_their_analysis(lib, tmp_path):
    """Rows an older version wrote into a version-3 database, as earlier code's open left them
    (the quick hash, no file_hash): the next scan reads those files in full, and a later touch
    keeps their analysis."""
    _start_alike(lib)
    _scan(tmp_path, lib)
    older = ("Qzv Clap B.wav", "Qzv Loop Fill.wav")
    with S.session_scope() as s:
        s.execute(text("UPDATE samples SET file_hash = NULL, file_mtime_ns = NULL "
                       "WHERE filename IN ('Qzv Clap B.wav', 'Qzv Loop Fill.wav')"))
    ids = {n: f["id"] for n, f in _facts(tmp_path).items()}
    for n in older:
        _analyzed(ids[n])
    got = _scan(tmp_path, lib)
    f = _facts(tmp_path)
    assert not got.get("changed")
    assert f["Qzv Clap A.wav"]["hash"] != f["Qzv Clap B.wav"]["hash"]
    assert f["Qzv Loop.wav"]["hash"] != f["Qzv Loop Fill.wav"]["hash"]
    for n in older:
        _bump(lib / "Acme" / ("Claps" if "Clap" in n else "Loops") / n)
    assert not _scan(tmp_path, lib).get("changed")
    assert all(_analysis(ids[n])[0] == 1 for n in older)


def _sync(tmp_path, lib, rows):
    db = tmp_path / "sononym.db"
    if db.exists():
        db.unlink()
    write_sononym_db(db, lib, [dict(rel=rel, modtime=m, size=n, categories=["Perc Claps"]) for rel, m, n in rows])
    return IMP.sync_from_sononym(sononym_db=db, library_root=lib)


def test_a_sononym_home_is_settled_on_its_first_sync_after_the_upgrade(lib, tmp_path):
    """The first sync after the upgrade reads in full the files whose
    first 8 KB another shares, though nothing is new in Sononym, and keeps their analysis; a
    size Sononym stores that isn't the file's doesn't stop it."""
    rels = ["Acme/Claps/Qzv Clap A.wav", "Acme/Claps/Qzv Clap B.wav", "Acme/Pads/Qzv Pad.wav"]
    _hit(lib / rels[0], 1200.0)
    _hit(lib / rels[1], 1700.0)
    _hit(lib / rels[2], 500.0, lead=0.0)
    sizes = [os.path.getsize(lib / r) for r in rels]
    rows = [(rels[0], 1, sizes[0]), (rels[1], 1, sizes[1] + 1), (rels[2], 1, sizes[2])]
    _sync(tmp_path, lib, rows)
    _from_before()
    with S.session_scope() as s:
        s.execute(text("UPDATE samples SET file_size_bytes = file_size_bytes + 1 WHERE filename = 'Qzv Clap B.wav'"))
    ids = {n: f["id"] for n, f in _facts(tmp_path).items()}
    for sid in ids.values():
        _analyzed(sid)
    got = _sync(tmp_path, lib, rows)                                    # nothing new in Sononym
    f = _facts(tmp_path)
    assert f["Qzv Clap A.wav"]["hash"] != f["Qzv Clap B.wav"]["hash"]
    assert got["created"] == 0 and got["updated"] == 0 and not got.get("changed")
    assert got.get("read_in_full") == 2                                 # the claps, not the pad
    assert all(_analysis(sid)[0] == 1 for sid in ids.values())
    assert _sync(tmp_path, lib, rows).get("read_in_full") == 0          # settled: nothing more to read


def test_sononym_sees_a_same_size_edit_on_a_row_from_before(lib, tmp_path):
    """Sononym reports a file's time moved: a row from before with the same size and first
    8 KB is analyzed again; a row with the content hash only when its bytes changed."""
    rels = ["Acme/Loops/Qzv Loop.wav", "Acme/Loops/Qzv Loop 2.wav", "Acme/Kicks/Qzv Kick.wav"]
    for r, hz in zip(rels, (300.0, 330.0, 60.0)):
        _hit(lib / r, hz, seconds=1.0, lead=0.0)
    sizes = [os.path.getsize(lib / r) for r in rels]
    _sync(tmp_path, lib, [(r, 1, n) for r, n in zip(rels, sizes)])
    _from_before(["Qzv Loop.wav", "Qzv Loop 2.wav"])                    # the kick has its content hash
    ids = {n: f["id"] for n, f in _facts(tmp_path).items()}
    for sid in ids.values():
        _analyzed(sid)
    _edit_tail(lib / rels[0])
    _bump(lib / rels[0])
    _bump(lib / rels[2])                                                # touched only
    got = _sync(tmp_path, lib, [(rels[0], 2, sizes[0]), (rels[1], 1, sizes[1]), (rels[2], 2, sizes[2])])
    assert got.get("changed") == 1
    assert _analysis(ids["Qzv Loop.wav"])[0] == 0
    assert _analysis(ids["Qzv Loop 2.wav"])[0] == 1 and _analysis(ids["Qzv Kick.wav"])[0] == 1


def test_a_rating_stored_with_a_quick_hash_follows_only_a_file_of_its_name(tmp_path):
    """A rating whose file is gone, stored with the hash of its first 8 KB, doesn't move to
    another file that only starts like it; it moves to one of the same name."""
    from fourier.packs.ratings import load_store, rekey_by_hash, save_store

    class Sess:
        def __init__(self, rows):
            self.rows = rows

        def execute(self, q):
            rows = self.rows

            class R:
                def all(self):
                    return rows
            return R()

    other = tmp_path / "Acme" / "Qzv Clap B.wav"
    moved = tmp_path / "Moved" / "Qzv Clap A.wav"
    for p in (other, moved):
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"x")
    store = str(tmp_path / "ratings.json")
    rating = {"verdict": "drop", "category": "CLAPS", "hash": "q1"}
    save_store({"version": 1, "ratings": {"/gone/Qzv Clap A.wav": dict(rating)},
                "colors": {}, "auto_misfiled": {}}, store)
    s = rekey_by_hash(Sess([(str(other), "h2", "q1")]), store, log=lambda x: None)
    assert s["moved"] == 0 and "/gone/Qzv Clap A.wav" in load_store(store)["ratings"]
    s = rekey_by_hash(Sess([(str(other), "h2", "q1"), (str(moved), "h1", "q1")]), store, log=lambda x: None)
    assert s["moved"] == 1 and str(moved) in load_store(store)["ratings"]


def test_the_clap_index_is_stale_when_a_samples_analysis_was_dropped(lib, tmp_path, monkeypatch):
    """forget_analysis drops a sample's CLAP embedding; the index still holds its vector, so
    curation rebuilds it (index_stale compares the samples, not only their count)."""
    from fourier.analysis import clap_features as CF
    from fourier.packs.curate.prompts import index_stale
    monkeypatch.setattr(CF, "_index_path", lambda: tmp_path / "clap_index.npz")
    _hit(lib / "Acme" / "Kicks" / "Qzv Kick 1.wav", 60.0)
    _hit(lib / "Acme" / "Kicks" / "Qzv Kick 2.wav", 70.0)
    _scan(tmp_path, lib)
    ids = sorted(f["id"] for f in _facts(tmp_path).values())
    with S.session_scope() as s:
        for i in ids:
            s.add(SampleFeatures(sample_id=i, clap_embedding=CF.embedding_to_bytes(np.ones(512) * i)))
    with S.session_scope() as s:
        CF.build_index(s)
        assert index_stale(s)[0] is False
        IMP.forget_analysis(s, ids[0])
        s.add(SampleFeatures(sample_id=ids[0]))                         # analyzed again, CLAP not yet
    with S.session_scope() as s:
        assert index_stale(s)[0] is True


def test_a_row_an_older_version_synced_keeps_its_analysis_in_a_sononym_home(lib, tmp_path):
    """Sononym mode: a row an older version wrote (the quick hash, no file_hash) is read in
    full by the next sync, and a later touch Sononym reports keeps its analysis."""
    rels = ["Acme/Claps/Qzv Clap A.wav", "Acme/Claps/Qzv Clap B.wav"]
    _hit(lib / rels[0], 1200.0)
    _hit(lib / rels[1], 1700.0)
    rows = [(r, 1, os.path.getsize(lib / r)) for r in rels]
    _sync(tmp_path, lib, rows)
    with S.session_scope() as s:
        s.execute(text("UPDATE samples SET file_hash = NULL, file_mtime_ns = NULL "
                       "WHERE filename = 'Qzv Clap B.wav'"))
    sid = _facts(tmp_path)["Qzv Clap B.wav"]["id"]
    _analyzed(sid)
    got = _sync(tmp_path, lib, rows)
    f = _facts(tmp_path)
    assert got.get("read_in_full") == 1 and not got.get("changed")
    assert f["Qzv Clap A.wav"]["hash"] != f["Qzv Clap B.wav"]["hash"] and f["Qzv Clap B.wav"]["mtime"]
    _bump(lib / rels[1])
    got = _sync(tmp_path, lib, [rows[0], (rels[1], 2, rows[1][2])])
    assert not got.get("changed") and _analysis(sid)[0] == 1


# --- times that moved without the bytes: a copy or restore, a clock shift ---------------------

def _shift(p: Path, ns: int):
    st = os.stat(p)
    os.utime(p, ns=(st.st_atime_ns, st.st_mtime_ns + ns))


def _upgraded(lib, tmp_path, n, frac=123_456_789):
    """n rows from before (the quick hash and the whole seconds of their time), each
    analyzed. frac: the files' times past the whole second."""
    paths = [_hit(lib / "Acme" / "Kicks" / f"Qzv Kick {i:02}.wav", 50.0 + i, seconds=0.3, lead=0.0)
             for i in range(n)]
    for p in paths:
        st = os.stat(p)
        os.utime(p, ns=(st.st_atime_ns, (st.st_mtime_ns // 10**9 // 2) * 2 * 10**9 + frac))
    _scan(tmp_path, lib)
    _from_before()
    ids = {n: f["id"] for n, f in _facts(tmp_path).items()}
    for sid in ids.values():
        _analyzed(sid)
    got = _scan(tmp_path, lib)                                      # the first scan after the upgrade
    assert not got.get("changed") and not got.get("read_in_full")
    return paths, ids


def test_a_library_copied_without_its_times_keeps_its_analysis(lib, tmp_path):
    """Many rows from before whose times moved with the same size, first 8 KB and header at
    once are a copy or a restore that didn't keep the times: read in full, analysis kept, and
    counted (the scan says so in one line)."""
    from fourier.cli.ingest import times_moved_line
    paths, ids = _upgraded(lib, tmp_path, IMP.MANY_TIMES_MOVED + 1)
    for p in paths:
        _shift(p, 37 * 10**9 + 1)
    got = _scan(tmp_path, lib)
    assert not got.get("changed") and got.get("times_moved") == len(paths)
    assert all(_analysis(sid)[0] == 1 for sid in ids.values())
    f = _facts(tmp_path)
    assert all(x["hash"] != x["quick"] for x in f.values())            # exact from here
    lines = times_moved_line(got["times_moved"])
    assert f"{len(paths)} file(s)" in lines and "analysis kept" in lines and "--force" in lines, lines
    _shift(paths[0], 5 * 10**9)                                         # touched again: the content hash decides
    assert not _scan(tmp_path, lib).get("changed")


@pytest.mark.parametrize("shift", ["hour", "dst-on-fat", "seconds-cut"])
def test_a_clock_shift_on_a_row_from_before_keeps_its_analysis(lib, tmp_path, shift):
    """A time moved by whole hours (a drive's time zone or daylight saving time), or cut to
    whole seconds by a copy, is the same file when the size, first 8 KB and header are: even
    for a few files. (A row from before keeps only the whole seconds of its time, so only a
    file whose time has no fraction can be told apart from an edit.)"""
    paths, ids = _upgraded(lib, tmp_path, 2, frac=0)
    for p in paths:
        st = os.stat(p)
        t = st.st_mtime_ns
        new = {"hour": t + 3600 * 10**9, "seconds-cut": t // 10**9 * 10**9,
               "dst-on-fat": (t // (2 * 10**9)) * 2 * 10**9 - 3600 * 10**9}[shift]
        os.utime(p, ns=(st.st_atime_ns, new))
    got = _scan(tmp_path, lib)
    assert not got.get("changed") and not got.get("times_moved")
    assert all(_analysis(sid)[0] == 1 for sid in ids.values())


def test_a_few_moved_times_on_rows_from_before_are_taken_as_edits(lib, tmp_path):
    """A few rows from before with a moved time and the same size, first 8 KB and header
    can't be told from an edit past the first 8 KB: they're analyzed again."""
    paths, ids = _upgraded(lib, tmp_path, 3)
    for p in paths:
        _shift(p, 37 * 10**9 + 1)
    got = _scan(tmp_path, lib)
    assert got.get("changed") == 3 and not got.get("times_moved")
    assert all(_analysis(sid)[0] == 0 for sid in ids.values())


def test_sononym_keeps_the_analysis_of_a_library_copied_without_its_times(lib, tmp_path):
    rels = [f"Acme/Kicks/Qzv Kick {i:02}.wav" for i in range(IMP.MANY_TIMES_MOVED + 1)]
    for i, r in enumerate(rels):
        _hit(lib / r, 50.0 + i, seconds=0.3, lead=0.0)
    rows = [(r, int(os.stat(lib / r).st_mtime), os.path.getsize(lib / r)) for r in rels]
    _sync(tmp_path, lib, rows)
    _from_before()
    ids = {n: f["id"] for n, f in _facts(tmp_path).items()}
    for sid in ids.values():
        _analyzed(sid)
    for r in rels:
        _shift(lib / r, 37 * 10**9 + 1)
    got = _sync(tmp_path, lib, [(r, int(os.stat(lib / r).st_mtime), n) for r, _t, n in rows])
    assert not got.get("changed") and got.get("times_moved") == len(rels)
    assert all(_analysis(sid)[0] == 1 for sid in ids.values())


def test_an_open_takes_no_write_lock(tmp_path):
    """Opening a version-3 database only reads it: an open waits for no other process's write."""
    import sqlite3
    path = tmp_path / "t.db"
    S.init_db(path)
    S._engine.dispose()
    S._engine = S._SessionLocal = None
    e = create_engine(URL.create("sqlite", database=str(path)), connect_args={"timeout": 0.2})
    other = sqlite3.connect(path)
    try:
        other.execute("BEGIN IMMEDIATE")                                # another process writing
        M.check(e, path)
        assert M.migrate(e) == []
    finally:
        other.rollback()
        other.close()
        e.dispose()


# --- the files you rated, hold, bar or have picked: read in full before anything starts like them ----

def _known(lib, tmp_path, monkeypatch):
    """A library scanned before schema 3, no two files alike at the start: five files that matter,
    each for its own reason, and one that doesn't."""
    import json
    import re

    from fourier.packs import curate_config
    from fourier.packs.ratings import save_store
    monkeypatch.setenv("FOURIER_HOME", str(tmp_path / "home"))
    (tmp_path / "home").mkdir()
    names = ("Rated", "Taught", "Held", "Barred", "Picked", "Other")
    paths = {n: _hit(lib / "Acme" / "Hits" / f"Qzv {n}.wav", 300.0 + 40 * i, lead=0.0) for i, n in enumerate(names)}
    _scan(tmp_path, lib)
    _from_before()
    quick = _facts(tmp_path)[paths["Rated"].name]["quick"]
    save_store({"version": 1,
                "ratings": {str(paths["Rated"]): {"verdict": "keep", "category": "CLAPS", "hash": quick}},
                "taught": {str(paths["Taught"]): {"stars": 3, "category": "CLAPS"},
                           "/gone/Qzv Lost.wav": {"stars": 2, "category": "CLAPS"}},
                "held": {str(paths["Held"]): {"since": "2026-01-01"}}})
    monkeypatch.setattr(curate_config, "NEVER_PICK", re.compile(r"^Acme/Hits/Qzv Barred\.wav$"))
    master = Path(places.master_dir())
    master.mkdir(parents=True)
    (master / "manifest.json").write_text(json.dumps({"categories": {"CLAPS": {"entries": [
        {"family": "a", "out": "a/Qzv_Picked.wav", "src": str(paths["Picked"])}]}}}))
    return paths


def test_files_that_matter_are_read_in_full_by_the_next_scan(lib, tmp_path, monkeypatch):
    """Rated, taught, held, barred and picked files get their full hash though nothing else starts
    like them; the first 8 KB's hash stays, the analysis stays, and the scan after reads nothing."""
    paths = _known(lib, tmp_path, monkeypatch)
    before = _facts(tmp_path)
    for f in before.values():
        _analyzed(f["id"])
    got = _scan(tmp_path, lib)
    after = _facts(tmp_path)
    assert got.get("read_in_full") == 5 and not got.get("changed")
    for n, p in paths.items():
        b, a = before[p.name], after[p.name]
        assert a["quick"] == b["quick"] == b["hash"]
        assert (a["hash"] == IMP._hashes(p)[1] != a["quick"]) is (n != "Other"), n
        assert _analysis(a["id"]) == (1, 1)
    assert _scan(tmp_path, lib).get("read_in_full") == 0


@pytest.mark.parametrize("taken", [False, True])
def test_a_rating_follows_its_file_past_one_that_starts_alike(lib, tmp_path, monkeypatch, taken):
    """The rated file is renamed, and another with its first 8 KB and size has its old name (and
    with taken, its old path): the rating goes with the sound."""
    from fourier.packs.ratings import load_store, rekey_by_hash
    p = _known(lib, tmp_path, monkeypatch)["Rated"]
    _scan(tmp_path, lib)
    with S.session_scope() as s:
        out = rekey_by_hash(s, log=lambda m: None)
    assert out["changed"] == 0 and out["moved"] == 0            # a longer hash of the same sound
    new = p.with_name("Qzv Renamed.wav")
    decoy = lib / "Zorbl" / p.name
    decoy.parent.mkdir()
    shutil.copy2(p, decoy)
    _edit_tail(decoy)
    os.rename(p, new)
    if taken:                                                   # ...at its old path too
        shutil.copyfile(decoy, p)
        _bump(p, 7)
    _scan(tmp_path, lib)
    with S.session_scope() as s:
        out = rekey_by_hash(s, log=lambda m: None)
    assert (out["moved"], out["changed"]) == (1, 0)
    assert set(load_store()["ratings"]) == {str(new)}


def test_a_scan_goes_on_past_a_store_it_cant_read(lib, tmp_path, monkeypatch, caplog):
    """A damaged ratings store or manifest is named and the scan still finishes, with the files the
    others name read in full."""
    _known(lib, tmp_path, monkeypatch)
    (tmp_path / "home" / "ratings.json").write_text("{")
    assert _scan(tmp_path, lib).get("read_in_full") == 2        # the barred and the picked
    assert "ratings.json, can't be read" in caplog.text

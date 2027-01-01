"""Rating a sound the master doesn't hold: `review rate` and `review import` find it in the
scanned library, and the next build follows."""
from __future__ import annotations

import json
import re

import pytest

from fourier.packs import answers
from fourier.packs import library_ratings as LR
from fourier.packs import why as W
from fourier.packs import why_log
from fourier.packs.ratings import drop_set, keep_pins, load_store, scorecard
from helpers import log_store
from test_ratings_without_live import LIB, _cli, _master

ROOT = "/lib/SampleLibrary"
# (library path, seconds, hash, the last build's home)
FILES = [("Northwind/Pack One/Tone Kick 01.wav", 0.5, "k1", "KICKS"),        # the master holds it
         ("Mirror/Tone Kick copy.wav", 0.5, "k1", None),                     # a byte copy of it
         ("Acme/Breaks/Zorbl Loop 07.wav", 5.8, "z7", "DRUMLOOPS"),
         ("Acme/Breaks/Zorbl Loop 08.wav", 5.8, "z8", None),                 # no home
         ("Acme/Breaks/Zorbl_100% Loop.wav", 5.8, "zp", "DRUMLOOPS"),
         ("Qzv/Again/Qzv Loop.wav", 4.0, "q1", "DRUMLOOPS"),
         ("Mirror/Qzv Loop.wav", 4.0, "q1", None),                           # a copy, in a mirror folder
         ("Acme/Impulse Responses/Hall Zorbl.wav", 2.0, "ir", None),
         ("Acme/Long/Zorbl Field.wav", 75.0, "lg", "FX"),
         ("Acme/Breaks/E\u0301tude 01.wav", 2.0, "et", None),
         ("One/Again.wav", 1.5, "tw", "FX"), ("Two/Encore.wav", 1.5, "tw", "FX"),     # byte copies
         ("Kit/round/Tone Kick 02.wav", 0.5, "xx", "KICKS")]      # a master file's path ends the same


@pytest.fixture
def lib(tmp_path, monkeypatch):
    from fourier.db import session as sess
    from fourier.db.models import MissingFile, Sample
    monkeypatch.setenv("FOURIER_HOME", str(tmp_path / "fhome"))
    monkeypatch.setattr(LR, "MIRROR_ROOT_RE", re.compile(r"^Mirror/"))
    monkeypatch.setattr(sess, "_engine", None)
    monkeypatch.setattr(sess, "_SessionLocal", None)
    (tmp_path / "fhome").mkdir()
    sess.init_db(tmp_path / "fhome" / "library.db")
    m = _master(tmp_path / "master")
    man = json.loads((m / "manifest.json").read_text())
    for c in ("DRUMLOOPS", "PHRASES", "FX", "CLAPS", "WAVES"):
        man["categories"][c] = {"entries": [{"family": "f", "out": f"f/{c}.wav", "src": f"{ROOT}/V/{c}.wav"}]}
    (m / "manifest.json").write_text(json.dumps(man))
    with sess.session_scope() as s:
        for i, (rel, dur, h, _home) in enumerate(FILES, 1):
            s.add(Sample(id=i, path=f"{ROOT}/{rel}", rel_path=rel, filename=rel.split("/")[-1],
                         duration_s=dur, file_hash=h))
        s.add(Sample(id=99, path=f"{ROOT}/Acme/Gone/Zorbl Gone.wav", rel_path="Acme/Gone/Zorbl Gone.wav",
                     filename="Zorbl Gone.wav", duration_s=1.0, file_hash="gone"))
        s.flush()
        s.add(MissingFile(sample_id=99, path=f"{ROOT}/Acme/Gone/Zorbl Gone.wav"))
    why_log.write_routes(m, {i: ["votes", home] for i, (_r, _d, _h, home) in enumerate(FILES, 1) if home})
    why_log.stamp_routes(m, "2000-01-01T00:00:00Z")
    yield m, str(tmp_path / "fhome" / "answers" / "ratings.json")
    if sess._engine is not None:
        sess._engine.dispose()


def _find(m, q):
    with LR.Library(str(m)) as x:
        return [(t["path"], t["category"]) for t in x.find(q)]


def test_a_query_finds_library_files_as_it_finds_the_masters(lib):
    m, _ = lib
    loop = ("Acme/Breaks/Zorbl Loop 07.wav", "DRUMLOOPS")
    assert _find(m, f"{ROOT}/{loop[0]}") == _find(m, loop[0]) == _find(m, "zorbl_loop 07") == [loop]
    assert [p for p, _c in _find(m, "Zorbl Loop")] == [loop[0], "Acme/Breaks/Zorbl Loop 08.wav"]
    assert _find(m, "100% loop") == [("Acme/Breaks/Zorbl_100% Loop.wav", "DRUMLOOPS")]     # % is a %
    assert _find(m, "Zorbl%07") == [] and _find(m, "  ") == [] and _find(m, "Zorbl Gone") == []
    # a byte copy of a file the master holds is that file; one in a mirror folder, its original
    assert _find(m, "Tone Kick copy") == [("KICKS/round/Tone_Kick_01.wav", "KICKS")]
    for q in ("étude 01", "ÉTUDE 01", "e\u0301tude_01"):        # any case, composed or not
        assert _find(m, q) == [("Acme/Breaks/E\u0301tude 01.wav", None)], q
    assert _find(m, "Mirror/Qzv Loop.wav") == _find(m, "Qzv Loop") == [("Qzv/Again/Qzv Loop.wav", "DRUMLOOPS")]


@pytest.mark.acceptance("A28")
def test_a_keep_on_a_file_outside_the_master_is_a_pin_for_the_next_build(lib):
    m, store = lib
    r = _cli("rate", "Zorbl Loop 07", "keep", "--from", str(m))
    assert r.exit_code == 0 and "the next build puts it in DRUMLOOPS" in r.output, r.output
    r = _cli("rate", "Zorbl Loop 08", "keep", "--from", str(m))
    assert r.exit_code == 2 and "keep --to CATEGORY" in r.output
    r = _cli("rate", "Zorbl Loop 08", "keep", "--to", "phrases", "--from", str(m))
    assert r.exit_code == 0 and "the next build puts it in PHRASES" in r.output, r.output
    r = _cli("rate", "Qzv Loop", "drop", "--from", str(m))
    assert r.exit_code == 0 and "every build leaves it out" in r.output, r.output
    a, b, q = (f"{ROOT}/{p}" for p in ("Acme/Breaks/Zorbl Loop 07.wav", "Acme/Breaks/Zorbl Loop 08.wav",
                                       "Qzv/Again/Qzv Loop.wav"))
    assert keep_pins(store) == {a: "DRUMLOOPS", b: "PHRASES"} and drop_set(store) == {q}
    got = load_store(store)["ratings"][a]
    assert (got["out"], got["family"], got["master"]) == (None, None, "manual")
    # nothing is lost: this master was built before the ratings
    assert scorecard(str(m), store)["totals"]["keeps_lost"] == 0
    assert "puts it in DRUMLOOPS" in W._pending(got, []) and W._pending(got, ["DRUMLOOPS"]) is None
    assert _cli("rate", "Zorbl Loop 07", "clear", "--from", str(m)).exit_code == 0
    assert keep_pins(store) == {b: "PHRASES"}


@pytest.mark.acceptance("A28")
def test_a_keep_no_build_could_follow_is_refused(lib):
    m, store = lib
    for args, why in ((("Hall Zorbl", "keep", "--to", "FX"), "impulse response"),
                      (("Zorbl Field", "keep"), "over the 60 s limit"),
                      (("Zorbl Loop 07", "misfiled", "--to", "PHRASES"), "isn't in the master"),
                      (("Zorbl Loop 07", "keep", "--to", "NOWHERE"), "no category 'NOWHERE'"),
                      (("Zorbl Loop 07", "keep", "--to", "WAVES"), "256 samples to 1 s"),
                      (("Zorbl Loop 07", "keep", "--to", "TOMS"), "the master has no TOMS"),
                      (("Zorbl Loop 07", "drop", "--to", "FX"), "goes with misfiled")):
        r = _cli("rate", *args, "--from", str(m))
        assert r.exit_code == 2 and why in " ".join(r.output.split()), r.output
    r = _cli("rate", "nothing like it", "keep", "--from", str(m))
    assert r.exit_code == 1 and "fourier tools scan" in " ".join(r.output.split())
    assert load_store(store)["ratings"] == {}


def test_byte_copies_hold_one_rating(lib):
    """Rating a copy of a rated file changes that file's rating: two Keeps on the same bytes, or
    a Keep and a Drop, would ask a build for what it can't do."""
    m, store = lib
    assert _cli("rate", "One/Again.wav", "keep", "--from", str(m)).exit_code == 0
    assert _cli("rate", "Two/Encore.wav", "keep", "--from", str(m)).exit_code == 0
    assert keep_pins(store) == {f"{ROOT}/One/Again.wav": "FX"}
    assert _cli("rate", "Encore", "drop", "--from", str(m)).exit_code == 0
    assert keep_pins(store) == {} and drop_set(store) == {f"{ROOT}/One/Again.wav"}


def test_a_whole_library_path_is_that_file(lib, monkeypatch):
    m, store = lib
    from fourier.packs import ratings as R
    real = R.rateable
    monkeypatch.setattr(R, "rateable", lambda d: [dict(t, short="Big/Kit/round/Tone Kick 02.wav")
                                                  if t["path"].endswith("Tone_Kick_02.wav") else t for t in real(d)])
    r = _cli("rate", "Kit/round/Tone Kick 02.wav", "drop", "--from", str(m))
    assert r.exit_code == 0 and drop_set(store) == {f"{ROOT}/Kit/round/Tone Kick 02.wav"}, r.output
    # ... also when a byte copy of it carries the rating
    monkeypatch.setattr(R, "rateable", lambda d: [dict(t, short="Big/Two/Encore.wav")
                                                  if t["path"].endswith("Tone_Kick_02.wav") else t for t in real(d)])
    assert _cli("rate", "One/Again.wav", "keep", "--from", str(m)).exit_code == 0
    assert _cli("rate", "Two/Encore.wav", "drop", "--from", str(m)).exit_code == 0
    assert f"{ROOT}/One/Again.wav" in drop_set(store) and f"{LIB}/Tone Kick 02.wav" not in drop_set(store)


def test_the_same_rating_again_isnt_news(lib):
    """A Keep a build lost, rated again, is still owed to verify; a Drop keeps the slot it left."""
    from fourier.packs.ratings import pending_keeps
    m, store = lib
    stamp = "2000-01-01T00:00:00Z"
    a, q = f"{ROOT}/Acme/Breaks/Zorbl Loop 07.wav", f"{ROOT}/Qzv/Again/Qzv Loop.wav"
    assert _cli("rate", "Zorbl Loop 07", "keep", "--from", str(m)).exit_code == 0
    assert pending_keeps(stamp, store) == {a}
    log_store({"ratings": {q: {"verdict": "drop", "category": "DRUMLOOPS", "out": "DRUMLOOPS/f/Qzv.wav"}}})
    answers.add("rate", {"sound": answers.GONE + a, "size": 0, "path": a}, {"stars": 4, "category": "DRUMLOOPS"},
                stored={"ratings": {"rated_in": "1999-01-01T00:00:00Z"}})
    assert _cli("rate", "Zorbl Loop 07", "keep", "--from", str(m)).exit_code == 0
    assert _cli("rate", "Qzv Loop", "drop", "--from", str(m)).exit_code == 0
    assert pending_keeps(stamp, store) == set()
    assert load_store(store)["ratings"][q]["category"] == "DRUMLOOPS"
    # a Keep somewhere else is news
    assert _cli("rate", "Zorbl Loop 07", "keep", "--to", "FX", "--from", str(m)).exit_code == 0
    assert pending_keeps(stamp, store) == {a}


def test_never_in_refuses_what_the_gate_leaves_out_despite_a_keep(monkeypatch):
    """The refusals mirror curate.gate._out_as_file: each leaves a pinned row out there too."""
    from types import SimpleNamespace as NS

    from fourier.packs import curate_config as CC
    from fourier.packs.curate import gate
    monkeypatch.setitem(CC.CATEGORIES["DRUMLOOPS"], "path_exclude", re.compile("zorblstep", re.I))
    monkeypatch.setattr("fourier.packs.rules.style_excluded", lambda rel, ex: (ex.findall(rel) or [None])[0])
    monkeypatch.setattr(gate, "style_excluded", lambda rel, ex: (ex.findall(rel) or [None])[0])
    for rel, dur, out in (("Acme/Impulse Responses/Hall.wav", 2.0, True), ("Acme/L/Field.wav", 61.0, True),
                          ("Acme/Zorblstep/Loop.wav", 4.0, True), ("Acme/Breaks/Loop.wav", 4.0, False)):
        path = f"{ROOT}/{rel}"
        g = NS(cfg=CC.CATEGORIES["DRUMLOOPS"], category="DRUMLOOPS", pins={path: "DRUMLOOPS"}, stats={}, prev={},
               out=lambda *a: None, out_prev=lambda *a: None, id2row={1: 0}, noise=re.compile("(?!)"),
               mirrors=(), soft=False, use_home=False, homes={}, set_peak={})
        row = NS(id=1, path=path, rel_path=rel, filename=rel.split("/")[-1], duration_s=dur, is_clipped=True,
                 peak_db=-1.0)
        assert gate._out_as_file(g, row) is out, rel
        assert bool(LR.never_in(dict(src=path, short=rel, duration_s=dur), "DRUMLOOPS")) is out, rel


def test_a_csv_rates_files_in_and_outside_the_master(lib, tmp_path):
    m, store = lib
    f = tmp_path / "r.csv"
    f.write_text("path,rating,category\n"
                 "Tone Snare 01,keep,\n"
                 "Acme/Breaks/Zorbl Loop 07.wav,keep,\n"
                 "Acme/Breaks/Zorbl Loop 08.wav,keep,DRUMLOOPS\n"
                 "Qzv Loop,drop,\n"
                 "Mirror/Qzv Loop.wav,drop,\n"                      # the same recording: counts once
                 "Hall Zorbl,keep,FX\n"                             # refused, with its reason
                 "Tone Kick 01,keep,CLAPS\n")                       # the master holds it
    r = _cli("import", str(f), "--from", str(m))
    flat = " ".join(r.output.split())
    assert r.exit_code == 1 and "rated 4 files (3 keep, 1 drop, 0 misfiled); 2 rows skipped" in flat, r.output
    assert "impulse response" in flat and "the master holds it" in flat
    assert keep_pins(store) == {f"{LIB}/Tone Snare 01.wav": "SNARES",
                                f"{ROOT}/Acme/Breaks/Zorbl Loop 07.wav": "DRUMLOOPS",
                                f"{ROOT}/Acme/Breaks/Zorbl Loop 08.wav": "DRUMLOOPS"}
    f.write_text("path,rating,category\nZorbl Loop 07,keep,\nZorbl Loop 07,keep,PHRASES\n")
    r = _cli("import", str(f), "--from", str(m))
    assert r.exit_code == 2 and "rate the same file differently" in " ".join(r.output.split())


def test_a_drop_no_build_ever_filed_is_read_everywhere(lib):
    """Its category is None, as is any Drop's on a file outside the master (it left no slot, so
    its set's other notes stay free): the store, the scorecard and the reach take it."""
    from fourier.packs.curate.reach import _rating_reach
    m, store = lib
    assert _cli("rate", "Zorbl Loop 08", "drop", "--from", str(m)).exit_code == 0
    src = f"{ROOT}/Acme/Breaks/Zorbl Loop 08.wav"
    assert load_store(store)["ratings"][src]["category"] is None and drop_set(store) == {src}
    assert scorecard(str(m), store)["totals"]["rated"] == 0
    assert _cli("score", "--from", str(m)).exit_code == 0
    assert src in _rating_reach().drops
    assert _cli("rate", "Zorbl Loop 07", "drop", "--from", str(m)).exit_code == 0         # (it has a home)
    assert load_store(store)["ratings"][f"{ROOT}/Acme/Breaks/Zorbl Loop 07.wav"]["category"] is None


def test_a_database_that_cant_be_read_is_one_line(lib, monkeypatch):
    m, _ = lib

    def broken(self, q):
        raise RuntimeError("no such column: zorbl\nmore")
    monkeypatch.setattr(LR.Library, "_rows", broken)
    r = _cli("rate", "Zorbl Loop 07", "keep", "--from", str(m))
    assert r.exit_code == 1 and "can't be read (no such column: zorbl)" in " ".join(r.output.split())
    assert "Traceback" not in r.output and "more" not in r.output


def test_hold_takes_a_whole_path_of_the_analyzed_library_only(lib, tmp_path):
    """A list of picks agreed to: a path that names no analyzed file changes nothing, a mirror folder's copy is its
    original, and one that has gone since can still be released."""
    from fourier.packs import ratings
    good, bad, gone = (tmp_path / f"{n}.txt" for n in ("good", "bad", "gone"))
    good.write_text("\ufeffAcme/Breaks/Zorbl Loop 07.wav\n\nMirror/Qzv Loop.wav\nOne/Again.wav\n", encoding="utf-8")
    bad.write_text("Acme/Breaks/Zorbl Loop 08.wav\nZorbl Loop\nAcme/Breaks\n")
    r = _cli("hold", str(bad))
    assert r.exit_code == 1 and "nothing changed" in " ".join(r.output.split()) and not ratings.agreed()
    assert _cli("hold", str(good), "--note", "agreed").exit_code == 0
    assert ratings.agreed() == {f"{ROOT}/Acme/Breaks/Zorbl Loop 07.wav", f"{ROOT}/Qzv/Again/Qzv Loop.wav", f"{ROOT}/One/Again.wav"}
    ratings.hold([f"{ROOT}/Acme/Was/Here.wav"])
    gone.write_text("Acme/Was/Here.wav\nOne/Again.wav\nNo/Such.wav\n")
    assert _cli("hold", str(gone), "--release").exit_code == 1 and len(ratings.agreed()) == 4
    gone.write_text("Acme/Was/Here.wav\n")
    assert "1 of 1" in _cli("hold", str(gone), "--release").output
    assert "3 of 3" in _cli("hold", str(good), "--release").output and not ratings.agreed()       # the same list lets them go

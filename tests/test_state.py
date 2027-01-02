"""What a build starts from (packs/state.py): the previous build, the ratings and the database. One that
isn't there is a first build; one that is there and can't be read stops the build in one line."""
import json
import os
import shutil
import sqlite3

import pytest
from click.testing import CliRunner

from fourier.db import session as sess
from fourier.packs import answers, ratings, state
from fourier.packs.curate import fetch, parallel, reach, sticky
from fourier.packs.progress import fingerprint
from helpers import empty_library, log_store

SRC = "/x/SampleLibrary/Acme/Kits/Qzv Boom.wav"
BUILD = {"version": 3, "categories": {"KICKS": {"entries": [{"src": SRC, "family": "deep", "out": "deep/Qzv_Boom.wav"}]}}}
RATINGS = {"version": 1, "ratings": {SRC: {"verdict": "keep", "category": "KICKS"}}}


@pytest.fixture
def home(tmp_path, monkeypatch):
    """A home with a previous build, a Keep and a database."""
    monkeypatch.setenv("FOURIER_HOME", str(tmp_path))
    monkeypatch.delenv("FOURIER_NO_STICKY", raising=False)
    monkeypatch.setattr(sticky, "_PREV_FAMS", {})
    monkeypatch.setattr(reach, "_REACH", {})
    monkeypatch.setattr(reach, "_MATES", {})
    monkeypatch.setattr(sess, "_PATH", None)
    old = sess._engine, sess._SessionLocal
    sess._engine = sess._SessionLocal = None
    (tmp_path / "builds").mkdir()
    (tmp_path / "builds" / "20260101T000000Z.json").write_text(json.dumps(BUILD))
    sess.init_db(tmp_path / "library.db")
    log_store(RATINGS)
    yield tmp_path
    if sess._engine is not None:
        sess._engine.dispose()
    sess._engine, sess._SessionLocal = old


def _cut(path):
    path.write_bytes(path.read_bytes()[:40])


def _one_line(e, *says):
    assert "\n" not in str(e.value) and all(str(s) in str(e.value) for s in says), e.value


def _starts():
    """What a whole build does before its first category."""
    with sess.session_scope() as s:
        return fingerprint(s, ["KICKS"], {})


def test_what_can_be_read_is(home):
    assert _starts()
    assert sticky._previous_families("KICKS") == {"deep": {SRC}}
    assert state.keeps() == {SRC: "KICKS"}


def test_a_first_build_has_none_of_it(home):
    (home / "builds" / "20260101T000000Z.json").unlink()
    shutil.rmtree(home / "answers")
    os.remove(answers.mark_path())
    assert _starts()
    assert sticky._previous_families("KICKS") == {} and state.keeps() == {}


@pytest.mark.acceptance("A8")
@pytest.mark.parametrize("damage", [_cut, lambda p: p.write_text("[]"), lambda p: p.write_text("{}")])
def test_a_previous_build_that_cant_be_read_stops_the_build(home, damage, monkeypatch):
    f = home / "builds" / "20260101T000000Z.json"
    damage(f)
    with pytest.raises(state.Unreadable) as e:
        _starts()
    _one_line(e, f, "can't be read", "manifest.json")
    with pytest.raises(state.Unreadable):                   # one category's build, and a worker's
        sticky._previous_families("KICKS")
    monkeypatch.setenv("FOURIER_NO_STICKY", "1")            # a fresh build keeps no pick of it
    assert _starts() and sticky._previous_families("KICKS") == {}


@pytest.mark.acceptance("A8")
@pytest.mark.parametrize("damage", [_cut, lambda p: p.write_text("[]"),
                                    lambda p: p.write_text(json.dumps({"ratings": {SRC: {"verdict": "keep"}}}))])
def test_ratings_that_cant_be_read_stop_the_build(home, damage):
    damage(home / "answers" / "ratings.json")
    with pytest.raises(state.Unreadable) as e:
        _starts()
    _one_line(e, home / "answers" / "ratings.json", "can't be read")
    from fourier.packs.curate_config import CATEGORIES
    with sess.session_scope() as s, pytest.raises(state.Unreadable):
        fetch._fetch_rows(s, CATEGORIES["KICKS"], "KICKS")


@pytest.mark.acceptance("A8")
@pytest.mark.parametrize("damage", ["cut", "empty", "cut, and nothing says how long it was", "empty, and nothing says how long it was", "unreadable"])
def test_an_answer_log_that_cant_be_read_stops_the_build(home, damage):
    from fourier.cli._app import answers_in
    answers_in()                                        # whole, it's what the build reads
    log = home / "answers" / "log.jsonl"
    log.write_bytes(b"" if damage.startswith("empty") else log.read_bytes()[:-30])
    if "nothing says" in damage:
        os.remove(answers.mark_path())
    if damage == "unreadable":
        log.unlink()
        log.mkdir()
    with pytest.raises(state.Unreadable) as e:
        answers_in()
    _one_line(e, log)


@pytest.mark.acceptance("A8")
@pytest.mark.parametrize("left", ["the old store", "the worked out one", "only the note of how long the log was"])
def test_ratings_without_their_log_stop_every_command(home, monkeypatch, left):
    """Nothing is scanned, built or written, and no new log is started over them."""
    from fourier.cli import build as cli_build
    from fourier.cli import main
    monkeypatch.setattr(cli_build, "_scan_library", lambda *a: pytest.fail("it scanned"))
    if left.startswith("only"):
        shutil.rmtree(home / "answers")
    else:
        os.remove(answers.log_path())
        os.remove(answers.mark_path())
        if left == "the old store":
            (home / "answers" / "ratings.json").rename(home / "ratings.json")
    says = "holds ratings, and the answer log" if "store" in left or "worked" in left else "are gone"
    for args in (["build", "--all", "--no-scan", "--out", f"{home}-master"], ["review", "rate", "x", "4"]):
        out = CliRunner().invoke(main, args, terminal_width=300)
        assert out.exit_code and says in " ".join(out.output.split()) and "--restore" in out.output, out.output
    for does in (state.keeps, lambda: ratings.hold([SRC]), lambda: ratings.say_of(SRC, "right", "KICKS")):
        with pytest.raises(state.Unreadable, match=says):
            does()
    assert not os.path.exists(answers.log_path())


def test_a_first_answer_starts_the_log_and_needs_a_library(tmp_path, monkeypatch):
    monkeypatch.setenv("FOURIER_HOME", str(tmp_path / "new"))
    with pytest.raises(state.Unreadable, match="tools scan"):
        ratings.hold([SRC])
    assert not os.path.exists(answers.log_path())
    empty_library(tmp_path / "new")
    assert ratings.hold([SRC]) == 1 and ratings.agreed() == {SRC} and [r["act"] for r in answers.check()] == ["kinds", "hold"]


@pytest.mark.parametrize("jobs", [1, 2])
def test_a_database_locked_part_way_is_said_once_and_named(home, monkeypatch, jobs):
    from fourier.cli import build

    def locked(*a, **k):
        raise sqlite3.OperationalError("database is locked")
    monkeypatch.setattr(parallel.curate, "build_taxonomy", locked)
    if jobs == 1:
        with pytest.raises(sqlite3.OperationalError):   # (_curate_next names it)
            build._build_serial(["KICKS", "HATS"], [], str(home / "out"), None, [], [], False, {})
    else:
        monkeypatch.setattr(parallel, "_WORKER", dict(homes=None, support=None, votes=None, opts={}))
        with pytest.raises(state.Unreadable, match="library.db, can't be read"):
            parallel._stop_on_unsafe(None, parallel._worker_build("KICKS", str(home / "out"))[3])


@pytest.mark.acceptance("A8")
@pytest.mark.parametrize("read", [
    lambda: reach._rating_reach(misfiled={SRC: "KICKS"}, drops={}, scopes={}, auto=()),
    lambda: reach._reaching({SRC: "good"}), lambda: reach._folder_mates({SRC}), sticky._moved_paths,
    lambda: parallel._entry_roots([SRC])])
def test_a_locked_database_stops_the_build(home, read):
    read()
    reach._REACH.clear()
    reach._MATES.clear()
    with sess._engine.connect() as c:                       # (or each read waits 5 seconds for the lock)
        c.exec_driver_sql("PRAGMA journal_mode=DELETE")
    sess._engine.dispose()
    other = sqlite3.connect(home / "library.db", isolation_level=None)
    other.execute("BEGIN EXCLUSIVE")
    try:
        with pytest.raises(state.Unreadable) as e:
            read()
        _one_line(e, home / "library.db", "locked")
    finally:
        other.close()


def test_a_worker_that_meets_one_stops_the_whole_build(home, monkeypatch):
    def build(*a, **k):
        sticky._previous_families("KICKS")
    _cut(home / "builds" / "20260101T000000Z.json")
    monkeypatch.setattr(parallel.curate, "build_taxonomy", build)
    monkeypatch.setattr(parallel, "_WORKER", dict(homes=None, support=None, votes=None, opts={}))
    err = parallel._worker_build("KICKS", str(home / "out"))[3]
    with pytest.raises(state.Unreadable):
        parallel._stop_on_unsafe(None, err)


@pytest.mark.parametrize("error,plain", [
    (state.Unreadable("the previous build, /x/a.json, can't be read (Qzv)"), "the previous build, /x/a.json, can't be read"),
    (sqlite3.OperationalError("database is locked"), "can't be read (database is locked)"),
    (sqlite3.DatabaseError("database disk image is malformed"), "can't be read (database disk image is malformed)"),
    (sqlite3.DatabaseError("file is not a database"), "can't be read (file is not a database)"),
    (sqlite3.OperationalError("unable to open database file"), "can't be read (unable to open database file)"),
    (sqlite3.OperationalError("no such column: qzv"), None)])
def test_the_command_says_it_in_one_line(home, monkeypatch, error, plain):
    from fourier.cli import main

    def stop(*a, **k):
        raise error
    monkeypatch.setattr("fourier.cli.build._build", stop)
    r = CliRunner().invoke(main, ["build", "--no-scan", "--verbose"])
    said = r.output.split("stopped: ")[1].splitlines()
    if plain:
        assert r.exit_code == 2 and len(said) == 1 and plain in said[0]
    else:
        assert r.exit_code == 1 and "bug report" in said[1]

"""What a build starts from (packs/state.py): the previous build, the ratings and the database. One that
isn't there is a first build; one that is there and can't be read stops the build in one line."""
import json
import sqlite3
from types import SimpleNamespace

import pytest
from click.testing import CliRunner

from fourier.db import session as sess
from fourier.packs import state
from fourier.packs.curate import fetch, parallel, reach, sticky
from fourier.packs.progress import fingerprint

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
    (tmp_path / "ratings.json").write_text(json.dumps(RATINGS))
    sess.init_db(tmp_path / "library.db")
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
    (home / "ratings.json").unlink()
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
    damage(home / "ratings.json")
    with pytest.raises(state.Unreadable) as e:
        _starts()
    _one_line(e, home / "ratings.json", "can't be read")
    from fourier.packs.curate_config import CATEGORIES
    with sess.session_scope() as s, pytest.raises(state.Unreadable):
        fetch._fetch_rows(s, CATEGORIES["KICKS"], "KICKS")


def _harvest(home, monkeypatch):
    """The build's step before curation, with a master there. Returns what it said."""
    from fourier.cli import build
    said = []
    (home / "master").mkdir()
    (home / "master" / "manifest.json").write_text(json.dumps(BUILD))
    monkeypatch.setenv("FOURIER_CURATED_DIR", str(home / "master"))
    monkeypatch.setattr(build, "say_plain", lambda m, **k: said.append(m))
    return said, lambda: build._harvest_ratings(SimpleNamespace(out_dir=str(home / "master")))


@pytest.mark.acceptance("A8")
@pytest.mark.parametrize("text", ["", "[]", '{"ratings": []}'])
def test_with_a_master_there_too_the_build_names_the_ratings(home, monkeypatch, text):
    said, harvest = _harvest(home, monkeypatch)
    (home / "ratings.json").write_text(text)
    with pytest.raises(SystemExit):
        harvest()
    assert len(said) == 1 and f"your ratings, {home / 'ratings.json'}, can't be read" in said[0]
    assert "Put back a good copy" in said[0]


@pytest.mark.acceptance("A8")
@pytest.mark.parametrize("error", [sqlite3.OperationalError("database is locked"), KeyError("category"), OSError(28, "No space left on device")])
def test_an_error_as_ratings_follow_moved_files_stops_the_build(home, monkeypatch, error):
    _said, harvest = _harvest(home, monkeypatch)

    def fails(*a, **k):
        raise error
    monkeypatch.setattr("fourier.packs.ratings.rekey_by_hash", fails)
    with pytest.raises(type(error)):                    # (the command says it in one line, below)
        harvest()


@pytest.mark.acceptance("A8")
@pytest.mark.parametrize("damage", ["cut", "empty", "cut, and nothing says how long it was", "empty, and nothing says how long it was", "unreadable"])
def test_an_answer_log_that_cant_be_read_stops_the_build(home, monkeypatch, damage):
    from fourier.packs import answers
    monkeypatch.setenv("HOME", str(home / "user"))
    _said, harvest = _harvest(home, monkeypatch)
    answers.add("kinds", {}, {"right": {}, "names": {}})
    answers.add("list", {}, {"id": "x", "draw": "x"})
    harvest()                                           # whole, it's what the build reads
    log = home / "answers" / "log.jsonl"
    log.write_bytes(b"" if damage.startswith("empty") else log.read_bytes()[:-30])
    if "nothing says" in damage:
        (home / "user/.config/fourier").joinpath(answers.mark_path().rsplit("/", 1)[1]).unlink()
    if damage == "unreadable":
        log.unlink()
        log.mkdir()
    with pytest.raises(state.Unreadable) as e:
        harvest()
    _one_line(e, log)


@pytest.mark.acceptance("A8")
def test_after_going_back_from_the_log_a_build_stops_until_you_switch_again(home, monkeypatch):
    """Live's tags are older than the ratings then. Nothing is built, harvested or written."""
    from click.testing import CliRunner

    from fourier.cli import build as cli_build
    from fourier.cli import main
    from fourier.packs import answers, ratings
    monkeypatch.setenv("HOME", str(home / "user"))
    monkeypatch.setattr(cli_build, "_scan_library", lambda *a: pytest.fail("it scanned"))
    was = (home / "ratings.json").read_bytes()
    answers.add("kinds", {}, {"right": {}, "names": {}})
    (home / "answers").rename(home / "answers.off-20270101-120000")
    out = CliRunner().invoke(main, ["build", "--all", "--no-scan", "--out", f"{home}-master"], terminal_width=300)
    assert out.exit_code and "you went back from the answer log" in " ".join(out.output.split()) and "answers.off-20270101" in out.output, out.output
    with pytest.raises(state.Unreadable, match="you went back"):
        ratings.harvest(f"{home}-master")
    assert ratings.keep_pins() and (home / "ratings.json").read_bytes() == was      # (reading them goes on)
    (home / "answers.off-20270101-120000").rename(home / "answers")
    ratings.not_after_going_back()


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

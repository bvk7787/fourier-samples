"""fourier trial accept, undo and finish (cli/accept.py), on made-up homes: whole before, whole after, and never a mixture."""
import hashlib
import json
import os
import signal
import sqlite3
import sys
import tomllib
from pathlib import Path

import numpy as np
import pytest

from childproc import run_child
from fourier import homelock, journal
from fourier.cli import accept as A
from fourier.cli import main
from fourier.cli import trial as T
from fourier.guards import REVIEW_INDEX
from fourier.packs import answers, why_log

pytestmark = pytest.mark.filterwarnings("ignore:This process .* is multi-threaded:DeprecationWarning")       # (_fourier forks)
WRITES = {"os.rename", "os.remove", "os.link", "os.rmdir", "os.mkdir", "os.truncate", "shutil.copyfile", "shutil.rmtree", "sqlite3.connect"}


def _put(p: Path, text="x") -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text)
    os.utime(p, (1.7e9, 1.7e9))


def _master(top: Path, lib: Path, version: str, files: dict) -> None:
    entries = []
    for name, text in files.items():
        _put(top / "KICKS" / name, text)
        entries.append({"src": str(lib / os.path.basename(name)), "out": name, "family": "f", "out_md5": hashlib.md5(text.encode()).hexdigest()})
    _put(top / "manifest.json", json.dumps({"fourier_manifest": 1, "generated": version, "categories": {"KICKS": {"entries": entries}}, "sets": {}}))


def _index(p: Path, ids) -> None:
    with open(p, "wb") as f:
        np.savez(f, ids=np.array(ids), embeddings=np.eye(len(ids), 8, dtype="float32"))
    np.save(p.with_name("clap_index.ids.npy"), np.array(ids))               # (the copies any command makes of it)
    np.save(p.with_name("clap_index.emb.npy"), np.eye(len(ids), 8, dtype="float32"))


def _database(p: Path, lib: Path, rows, mark) -> None:
    from fourier.db import session as S
    from fourier.db.models import Sample
    S.init_db(p)
    with S.session_scope() as s:
        for n in rows:
            s.add(Sample(path=str(lib / n), rel_path=n, filename=os.path.basename(n), file_size_bytes=len(os.path.basename(n)), file_hash=n, quick_hash=n, modified_at=0, duration_s=1.0))
    S._engine.dispose()
    S._engine = S._SessionLocal = None
    db = sqlite3.connect(p)
    db.execute("CREATE TABLE IF NOT EXISTS mark (v)")
    db.execute("INSERT INTO mark VALUES (?)", (mark,))
    db.commit()
    db.close()


def _rate(name, stars) -> None:
    files = answers.Files()
    try:
        answers.add("rate", files.subject(name), {"stars": stars, "category": "KICKS"})
    finally:
        files.close()


@pytest.fixture
def made(tmp_path, monkeypatch):
    """A home with a log, a master and a config, and a finished trial "t" of them that changes something of every kind."""
    home, master, lib, at = tmp_path / "home", tmp_path / "M", tmp_path / "lib", tmp_path / "home-trials/t"
    for n in ("same.wav", "old.wav", "both.wav", "new.wav"):
        _put(lib / n, n)
    config, overlay = tmp_path / "fourier.toml", tmp_path / "rules.yaml"
    _put(config, f'# mine\nlibrary = ["{lib}"]\noverlay = "rules.yaml"\n[output]\nmaster = "{master}"\n\n[advanced]   # rules\nSLOW_LOOP_SHARE = 0.1  # a note\n'
                 'DRUM_MACHINES_EXTRA = [\n  ["a", 9]]\n')
    _put(overlay, "advanced:\n  CLASSIC_BREAK_RE: a\n")
    for k in ("FOURIER_LIBRARY", "FOURIER_LOCK_DIR"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("FOURIER_HOME", str(home))
    monkeypatch.setenv("FOURIER_CONFIG", str(config))
    monkeypatch.setenv("FOURIER_RUNS_DIR", str(tmp_path / "runs"))
    (tmp_path / "runs").mkdir(mode=0o700)
    _master(master, lib, "2026-01-01T00:00:00Z", {"f/same.wav": "s", "f/old.wav": "o", "Fam/both.wav": "b1"})
    _put(home / "builds/1.json")
    _index(home / "clap_index.npz", [0, 1, 2])
    _put(home / "clap_index.unit.old.npy", "only in the old")
    _database(home / "library.db", lib, ["same.wav", "old.wav", "both.wav"], "old")
    for p, text in ((why_log.folder(master) / "KICKS.json", "old why"), (why_log.folder(master) / "GONE.json", "old why")):
        _put(p, text)
    (home / "answers").mkdir()
    answers._append([answers._line("kinds", {}, {"right": {}, "names": {}})])
    _rate("same.wav", 3)
    answers.catch_up()
    # the trial, as `fourier trial` leaves it
    monkeypatch.setattr(T, "_last_release", lambda: None)
    sets = ["SLOW_LOOP_SHARE=0.3", "CLASSIC_BREAK_RE=b"]
    edited = tmp_path / "edited.yaml"
    _put(edited, "advanced:\n  CLASSIC_BREAK_RE: c\n")
    base = T._base(master, str(config), str(overlay), sets, str(edited))
    at.mkdir(parents=True)
    T._copy_home(home, at / "home")
    T._clone(master, at / "master")
    T._checksums(base, at)
    T._write_config(at, T._with(tomllib.loads(config.read_text()), sets), str(edited))
    _put(at / "base.json", json.dumps(base))
    _put(at / T.MARK, T._mark("t"))
    T._clone(at / "master/manifest.json", at / "before.json")
    T.shutil.rmtree(at / "master")
    _master(at / "master", lib, "2026-01-02T00:00:00Z", {"f/same.wav": "s", "f/new.wav": "n", "fam2/both.wav": "b2"})
    _put(at / "master/CHANGELOG.md", f"see {at}/home/builds/2.changes.csv")
    _put(at / "home/builds/2.json")
    _index(at / "home/clap_index.npz", [0, 1])
    (at / "home/clap_index.unit.old.npy").unlink()
    _database(at / "home/library.db", lib, ["new.wav"], "new")
    with T._in_home(at):
        _put(why_log.folder(at / "master") / "KICKS.json", "new why")
    _put(at / "report.md")
    return tmp_path


def _rebase(made) -> None:
    """The trial as if it had started from the home as it is now."""
    home, at = made / "home", made / "home-trials/t"
    base = json.loads((at / "base.json").read_text())
    base["files"] = T._files(home, made / "M")
    base["sha256"] |= {str(p): T._sha(p) for p in (home / "library.db", home / "library.db-wal") if p.exists()}
    _put(at / "base.json", json.dumps(base))


def _killed_scan(made) -> None:
    """A process that died leaves what it committed in library.db-wal, and may have moved half of it into the database: without its
    -wal that database is damaged. The trial starts from both files."""
    home = made / "home"
    pid = os.fork()
    if not pid:
        db = sqlite3.connect(home / "library.db")
        db.execute("CREATE TABLE big (a INTEGER PRIMARY KEY, b TEXT)")
        db.execute("CREATE INDEX bi ON big (b)")
        db.executemany("INSERT INTO big (b) VALUES (?)", [(str(i * 7919 % 10007) * 9,) for i in range(2000)])
        db.commit()
        db.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        db.execute("PRAGMA wal_autocheckpoint=0")
        db.execute("DELETE FROM big WHERE a % 3 = 0")
        db.executemany("INSERT INTO big (b) VALUES (?)", [(str(i * 31) * 9,) for i in range(2000)])
        db.execute("INSERT INTO mark VALUES ('only in the -wal')")
        db.commit()
        os._exit(0)
    os.waitpid(pid, 0)
    wal = (home / "library.db-wal").read_bytes()
    size, last = int.from_bytes(wal[8:12], "big"), {}
    for at in range(32, len(wal) - size - 23, size + 24):
        last[int.from_bytes(wal[at:at + 4], "big")] = wal[at + 24:at + 24 + size]
    with open(home / "library.db", "r+b") as f:
        for n in sorted(last)[:len(last) // 2]:
            f.seek((n - 1) * size)
            f.write(last[n])
    _rebase(made)


def _look(top: Path, times=True) -> dict:
    """Everything of yours: home, master, settings, and the answers. Not the copies an undo keeps, nor what's worked out from the log."""
    out = {}
    for name in ("home", "M", "fourier.toml", "rules.yaml"):
        for p in [top / name] if (top / name).is_file() else sorted((top / name).rglob("*")):
            rel = str(p.relative_to(top))
            if p.is_file() and not rel.startswith(("home/accept", "home/run/", "home/cache/", "home/logs/", "home/answers/ratings.json")) \
                    and not rel.endswith((".lock", "-shm")) and (p.stat().st_size or not rel.endswith("-wal")):
                out[rel] = (p.read_bytes(), p.stat().st_mtime_ns if times else 0)
    return out


def _fourier(*args, die=None) -> tuple:
    """A command in a process of its own: (exit code, what it said, how often it wrote). die: killed just before that write."""
    r, w = os.pipe()
    pid = os.fork()
    if not pid:
        os.close(r)
        os.dup2(w, 1)
        os.dup2(w, 2)
        n = [0]

        def hook(event, a):
            if event in WRITES or event == "open" and isinstance(a[2], int) and a[2] & (os.O_WRONLY | os.O_RDWR | os.O_CREAT):
                n[0] += 1
                if n[0] == die:
                    os.kill(os.getpid(), signal.SIGKILL)
        sys.addaudithook(hook)
        code = 0
        try:
            from fourier.cli import _app
            _app.console.file = _app.notes.file = os.fdopen(1, "w")
            main.main(list(args), prog_name="fourier", standalone_mode=False)
        except SystemExit as e:
            code = e.code or 0
        except BaseException as e:                                  # noqa: BLE001
            os.write(1, repr(e).encode())
            code = 99
        _app.console.file.flush()
        os.write(1, f"\n@{n[0]}".encode())
        os._exit(code if isinstance(code, int) else 1)
    os.close(w)
    with os.fdopen(r, "rb") as f:
        said = f.read().decode()
    status = os.waitpid(pid, 0)[1]
    text, _, n = said.rpartition("\n@")
    return (os.waitstatus_to_exitcode(status), " ".join((text or said).split()), int(n) if n.isdigit() else 0)


def _ok(*args) -> str:
    code, said, _n = _fourier(*args)
    assert code == 0, said
    return said


def test_accept_puts_every_part_in_place_and_undo_brings_every_byte_back(made):
    before = _look(made)
    assert "is in place" in _ok("trial", "accept", "t")
    after = _look(made, times=False)
    assert {k[2:]: v[0].decode() for k, v in after.items() if k.startswith("M/KICKS")} == {
        "KICKS/f/same.wav": "s", "KICKS/f/new.wav": "n", "KICKS/fam2/both.wav": "b2"}
    assert after["home/clap_index.npz"] == ((made / "home-trials/t/home/clap_index.npz").read_bytes(), 0) and "home/clap_index.unit.old.npy" not in after
    assert "home/builds/2.json" in after and "home/builds/1.json" in after
    why = os.path.relpath(why_log.folder(made / "M"), made)
    assert after[f"{why}/KICKS.json"][0] == b"new why" and f"{why}/GONE.json" not in after
    db = sqlite3.connect(made / "home/library.db")
    assert [v for v, in db.execute("SELECT v FROM mark")] == ["old", "new"] and db.execute("PRAGMA integrity_check").fetchone() == ("ok",)
    db.close()
    assert after["rules.yaml"][0] == (made / "edited.yaml").read_bytes()
    text = after["fourier.toml"][0].decode()
    assert text.startswith("# mine\nlibrary") and "[advanced]   # rules\nCLASSIC_BREAK_RE = \"b\"\nSLOW_LOOP_SHARE = 0.3\nDRUM_MACHINES_EXTRA = [\n" in text and "home-trials" not in text
    assert str(made / "home/builds/2.changes.csv") in after["M/CHANGELOG.md"][0].decode()
    assert before["home/answers/log.jsonl"] == _look(made)["home/answers/log.jsonl"]
    assert "is back" in _ok("trial", "undo") and _look(made) == before and not any((made / "home/accepts").iterdir())
    assert "there's no accept to undo" in _fourier("trial", "undo")[1]       # one undo
    _ok("trial", "accept", "t")                                     # and the trial can be accepted again
    assert _look(made, times=False) == after
    _refused(made, "trial", "accept", "t", why="Run the trial again under another name")
    for word in T.WORDS:                                            # (`fourier trial undo` makes no trial)
        assert _fourier("trial", "accept", word)[1].endswith(f"there's no finished trial {word}")


def test_settings_without_a_file_to_go_in_are_refused(made):
    at = made / "home-trials/t/base.json"
    base = json.loads(at.read_text())
    for gone, why in (("overlay", "your config names none"), ("config", "there is none yet")):
        _put(at, json.dumps({**base, gone: None}))
        _refused(made, "trial", "accept", "t", why=why)


@pytest.mark.acceptance("A43")
@pytest.mark.slow
@pytest.mark.parametrize("what", ["accept", "undo"])
def test_a_kill_at_any_write_leaves_one_version_whole(made, what):
    """Killed before each write in turn, then the next command: everything is of one version, and nothing of the other is left."""
    _killed_scan(made)
    old = _look(made, times=False)
    assert "home/library.db-wal" in old
    _ok("trial", "accept", "t")
    new = _look(made, times=False)
    args = ("trial", "accept", "t") if what == "accept" else ("trial", "undo")
    if what == "accept":
        _ok("trial", "undo")
    start = old if what == "accept" else new
    writes = _fourier(*args)[2]
    assert writes > 40
    back = lambda: _ok("trial", "undo") if what == "accept" else _ok("trial", "accept", "t")     # noqa: E731
    back()
    seen = {"old": 0, "new": 0}
    for n in range(1, writes + 1):
        code, said, _n = _fourier(*args, die=n)
        assert code == -signal.SIGKILL, (n, said)
        if n % 3 == 0:
            _fourier("trial", "finish", die=n // 2 + 1)             # (and the one that finishes it is killed too)
        mixed = _look(made, times=False) != start and journal.going()
        _ok("trial", "finish")
        now = _look(made, times=False)
        assert now in (old, new), (n, sorted(k for k in now.keys() | old.keys() if now.get(k) not in (old.get(k), new.get(k))))
        assert not journal.going() and not [p for p in made.rglob("*.fourier-accept")]
        seen["old" if now == old else "new"] += 1
        assert not mixed or now != start                            # (once it had begun, it was finished)
        if now != start:
            back()
    assert seen["old"] > 3 and seen["new"] > 3


@pytest.mark.acceptance("A43")
@pytest.mark.slow
def test_an_accept_cut_off_can_go_back_instead(made):
    _killed_scan(made)
    old, writes = _look(made), _fourier("trial", "accept", "t")[2]
    _ok("trial", "undo")
    gone_back = 0
    for n in range(writes // 3, writes + 1):
        _fourier("trial", "accept", "t", die=n)
        if journal.going():
            _ok("trial", "undo")
            gone_back += 1
            assert _look(made) == old, n
        elif _look(made, times=False) != {k: (v[0], 0) for k, v in old.items()}:
            _ok("trial", "undo")
    assert gone_back > 3


def test_any_command_finishes_a_cut_off_accept_before_it_reads_the_settings(made):
    _ok("trial", "accept", "t")
    new = _look(made, times=False)
    writes = _fourier("trial", "undo")[2]
    for n in range(writes, 0, -1):
        _fourier("trial", "accept", "t", die=n)
        if journal.going():
            break
        if _look(made, times=False) == new:
            _ok("trial", "undo")
    with pytest.raises(journal.Unfinished, match="cut off"):        # (a script that skips the root command stops)
        from fourier.db import session
        session.init_db(made / "home/library.db")
    r = run_child([sys.executable, "-P", "-m", "fourier", "why", "--rules"], env={**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[1] / "src")})
    assert r.returncode == 0 and "finishing it first" in r.stderr and "cut off" not in r.stdout and _look(made, times=False) == new


def _refused(made, *args, why):
    was = _look(made)
    code, said, _n = _fourier(*args)
    assert code != 0 and why in said, said
    assert _look(made) == was and not journal.going()


def test_what_changed_since_the_trial_started_stops_an_accept(made):
    for path in ("home/library.db", "home/builds/3.json", "M/KICKS/f/same.wav", "fourier.toml", "rules.yaml"):
        p = made / path
        was = (p.read_bytes(), p.stat().st_mtime_ns) if p.exists() else None
        p.write_bytes((was[0] if was else b"") + b"#")
        _refused(made, "trial", "accept", "t", why="has changed since the trial started")
        if was:
            p.write_bytes(was[0])
            os.utime(p, ns=(was[1], was[1]))
        else:
            p.unlink()
    _put(made / "M/KICKS/mine.wav")
    _refused(made, "trial", "accept", "t", why="has changed since")
    (made / "M/KICKS/mine.wav").unlink()
    for p in (made / "M/KICKS/f/same.wav", made / "home/clap_index.npz"):       # (a new time alone isn't a change)
        os.utime(p)
    _ok("trial", "accept", "t")


def test_another_program_in_the_database_stops_it(made):
    db = sqlite3.connect(made / "home/library.db")
    db.execute("SELECT * FROM samples").fetchone()
    _refused(made, "trial", "accept", "t", why="another program has")
    db.close()
    _ok("trial", "accept", "t")


def test_what_a_killed_scan_saved_only_beside_the_database_comes_back(made):
    home = made / "home"
    _killed_scan(made)
    pair = lambda: [(home / n).read_bytes() for n in ("library.db", "library.db-wal")]     # noqa: E731
    before = pair()
    assert before[1]
    _ok("trial", "accept", "t")
    _ok("trial", "undo")
    assert pair() == before
    db = sqlite3.connect(home / "library.db")
    assert [v for v, in db.execute("SELECT v FROM mark")] == ["old", "only in the -wal"]
    assert db.execute("PRAGMA integrity_check").fetchone() == ("ok",)
    db.close()


@pytest.mark.parametrize("command", ["accept", "undo"])
def test_one_that_stops_with_the_database_held_changes_no_byte_of_it(made, monkeypatch, command):
    """(SQLite's last connection would write the -wal into library.db as it closes, and the trial would be refused for good.)"""
    _killed_scan(made)
    if command == "undo":
        _ok("trial", "accept", "t")
        pid = os.fork()
        if not pid:
            db = sqlite3.connect(made / "home/library.db")
            db.execute("PRAGMA wal_autocheckpoint=0")
            db.execute("INSERT INTO mark VALUES ('later')")
            db.commit()
            os._exit(0)
        os.waitpid(pid, 0)
        doc = json.loads((d := next((made / "home/accepts").iterdir()) / "journal.json").read_text())
        doc["after"] = T._files(made / "home", made / "M")
        for f in doc["files"]:
            if "/library.db" in f["live"]:
                f["new"] = T._sha(f["live"])
        _put(d, json.dumps(doc))
    was, write = _look(made), journal.write
    assert was["home/library.db-wal"][0]

    def full(doc):
        raise OSError(28, "No space left on device")
    monkeypatch.setattr(journal, "write", full)
    assert _fourier("trial", command, *["t"][:command == "accept"])[0] == 1
    assert _look(made) == was
    monkeypatch.setattr(journal, "write", write)
    _ok("trial", command, *["t"][:command == "accept"])


@pytest.mark.parametrize("wal", [False, True])
def test_an_answer_just_before_the_lock_stops_nothing(made, monkeypatch, wal):
    if wal:
        _killed_scan(made)
    alone = A._database_alone

    def then(db):
        _rate("both.wav", 2)
        return alone(db)
    monkeypatch.setattr(A, "_database_alone", then)
    assert "Your next build uses the 1 answer" in _ok("trial", "accept", "t")


def test_listening_in_live_stops_neither_an_accept_nor_an_undo(made):
    _put(made / "M/KICKS/f/same.wav.asd", "Live's")
    _ok("trial", "accept", "t")
    _put(made / "M/KICKS/f/new.wav.asd", "Live's")
    _put(made / "M/_REVIEW" / REVIEW_INDEX, '{"items": {}}')                       # (`fourier review queue`)
    _put(made / "home/models/sealed.npz", "a model")                # (nor does sealing a model: no build reads one)
    _put(made / "M/_REVIEW/notes.txt", "mine")
    _refused(made, "trial", "undo", why="Move it out of the master")
    (made / "M/_REVIEW/notes.txt").unlink()
    _ok("trial", "undo")
    assert (made / "home/models/sealed.npz").exists() and not (made / "M/KICKS/f/new.wav").exists()


def test_answers_given_after_the_trial_are_kept_by_accept_and_undo(made):
    _rate("both.wav", 2)
    files = answers.Files()
    on = files.subject("same.wav")
    files.close()
    answers._append([answers._line("now", on, on, by="fourier")])    # (a line of Fourier's own is no answer)
    assert "Your next build uses the 1 answer given since" in _ok("trial", "accept", "t")
    _rate("new.wav", 4)
    said = _ok("trial", "undo")
    assert "only the trial had them" in said and "- KICKS: new.wav: you rated it 4" in said
    stars = {r["on"]["path"].split("/")[-1]: r["is"]["stars"] for r in answers.check() if r["act"] == "rate"}
    assert stars == {"same.wav": 3, "both.wav": 2, "new.wav": 4}


def test_a_trial_that_loses_a_like_is_refused_by_the_answers_as_they_are_now(made):
    _rate("old.wav", 3)
    _refused(made, "trial", "accept", "t", why="it loses 1 sound you rated 4 or 3")


def _file_right(name, category):
    files = answers.Files()
    try:
        answers.add("right", files.subject(files.library_path(name)), {"category": category})
    finally:
        files.close()


@pytest.mark.parametrize("stars", [None, 2])
def test_a_filing_given_since_stops_nothing_and_is_named(made, stars):
    if stars:
        _rate("old.wav", stars)
    _file_right("old.wav", "KICKS")
    _file_right("same.wav", "TOMS")
    said = _ok("trial", "accept", "t")
    assert "This version doesn't have these where you filed them" in said
    assert "old.wav: you said it's filed right in KICKS, and it's out" in said and "same.wav: you said it's filed right in TOMS, and it's in KICKS" in said


def test_a_like_you_filed_since_is_still_a_like(made):
    _rate("old.wav", 3)
    _file_right("old.wav", "KICKS")
    _refused(made, "trial", "accept", "t", why="it loses 1 sound you rated 4 or 3")


def test_a_like_given_while_the_copies_are_made_counts(made, monkeypatch):
    staged, was = A._staged, _look(made)

    def slowly(*a):
        _rate("old.wav", 3)
        return staged(*a)
    monkeypatch.setattr(A, "_staged", slowly)
    code, said, _n = _fourier("trial", "accept", "t")
    assert code == 1 and "it loses 1 sound" in said and "Run the trial again under another name" in said
    now = _look(made)
    assert now.pop("home/answers/log.jsonl") != was.pop("home/answers/log.jsonl") and now == was


def test_a_like_given_as_it_goes_in_is_named(made, monkeypatch):
    finish = A._finish

    def then():
        _rate("old.wav", 3)
        finish()
    monkeypatch.setattr(A, "_finish", then)
    said = _ok("trial", "accept", "t")
    assert "is in place" in said and "this version doesn't have them where you want them" in said and "- KICKS: old.wav: you rated it 3" in said


@pytest.mark.parametrize("has_it", [True, False])
def test_a_liked_sound_whose_file_moved_is_still_that_sound(made, has_it):
    """Moved in the library, and only the trial's database has seen it: the trial keeps it, or it loses a like."""
    (made / "lib/sub").mkdir()
    os.rename(made / "lib/same.wav", made / "lib/sub/same.wav")
    at = made / "home-trials/t"
    db = sqlite3.connect(at / "home/library.db")
    db.execute("UPDATE samples SET path = ?, rel_path = 'sub/same.wav' WHERE filename = 'same.wav'", (str(made / "lib/sub/same.wav"),))
    db.commit()
    db.close()
    m = json.loads((at / "master/manifest.json").read_text())
    kicks = m["categories"]["KICKS"]
    kicks["entries"] = [{**e, "src": e["src"].replace("/lib/same", "/lib/sub/same"), "out_md5": "another"} for e in kicks["entries"] if has_it or "same" not in e["src"]]
    _put(at / "master/manifest.json", json.dumps(m))
    if has_it:
        assert "is in place" in _ok("trial", "accept", "t")
    else:
        _refused(made, "trial", "accept", "t", why="- KICKS: sub/same.wav: you rated it 3")


def test_what_changed_after_an_accept_stops_its_undo(made):
    _ok("trial", "accept", "t")
    _put(made / "home/builds/9.json")
    _refused(made, "trial", "undo", why="has changed since the accept")
    (made / "home/builds/9.json").unlink()
    (made / "fourier.toml").write_text((made / "fourier.toml").read_text() + "# later\n")
    _refused(made, "trial", "undo", why="has changed since the accept")


def test_lives_own_tags_neither_stop_it_nor_get_lost(made):
    from fourier.packs import ratings as R
    sidecar = made / "M/KICKS/f/Ableton Folder Info"
    tag = lambda word: _put(sidecar / "tags.xmp", R._render_xmp({"same.wav": {"keywords": [f"Mine|{word}"], "colors": []}}, "Live"))     # noqa: E731
    tag("First")
    _ok("trial", "accept", "t")
    said = lambda: "".join(p.read_text() for p in (made / "M").rglob("*.xmp"))     # noqa: E731
    assert "Mine|First" in said()
    for p in (made / "M").rglob("*.xmp"):
        p.unlink()
    tag("Second")
    _ok("trial", "undo")
    assert "Mine|Second" in said() and "Mine|First" not in said()


def test_an_accept_that_stops_leaves_the_last_undo(made, monkeypatch):
    before = _look(made)
    _ok("trial", "accept", "t")
    T._clone(made / "home-trials/t", made / "home-trials/u")
    _put(made / "home-trials/u" / T.MARK, T._mark("u"))
    _put(made / "home-trials/u/base.json", json.dumps({**json.loads((made / "home-trials/u/base.json").read_text()), "files": T._files(made / "home", made / "M"),
                                                       "sha256": {}, "set": [], "overlay_from": None}))
    monkeypatch.setattr(A, "_changes", lambda *a: (_ for _ in ()).throw(OSError(28, "No space left on device")))
    _refused(made, "trial", "accept", "u", why="No space left")
    assert len(list((made / "home/accepts").iterdir())) == 1
    _ok("trial", "undo")
    assert _look(made) == before


def test_a_command_that_read_the_settings_before_an_accept_stops(made, capsys):
    from fourier.cli import _app
    journal.seen()
    _ok("trial", "accept", "t")
    with pytest.raises(SystemExit):
        _app.hold_home()
    homelock.release()
    assert "had read the settings before" in " ".join(capsys.readouterr().out.split())
    _ok("trial", "undo")                        # (a command of its own isn't held to what another one saw)


def test_finders_file_in_the_copies_and_one_that_cant_be_removed_stop_nothing(made, monkeypatch):
    before = _look(made)
    _ok("trial", "accept", "t")
    _put(next((made / "home/accepts").glob("*/old/master")) / ".DS_Store")
    rmtree = A.rmtree_own

    def locked(p):
        raise PermissionError(1, "Operation not permitted", str(p))
    monkeypatch.setattr(A, "rmtree_own", locked)
    assert "delete that folder when you can" in _ok("trial", "undo")
    monkeypatch.setattr(A, "rmtree_own", rmtree)
    now = _look(made)
    now.pop("M/.DS_Store", None)
    assert now == before
    _ok("trial", "accept", "t")


def test_an_undo_that_fails_half_way_says_so_and_the_next_command_finishes_it(made, monkeypatch):
    before = _look(made)
    _ok("trial", "accept", "t")
    clone, n = A._clone, []

    def full(src, dst):
        n.append(dst)
        if len(n) == 3:
            raise OSError(28, "No space left on device")
        clone(src, dst)
    monkeypatch.setattr(A, "_clone", full)
    code, said, _n = _fourier("trial", "undo")
    assert code == 1 and "the undo isn't finished" in said and "of two versions now" in said and "the next `fourier` command finishes it" in said
    monkeypatch.setattr(A, "_clone", clone)
    _ok("trial", "finish")
    assert _look(made) == before


def test_the_home_spelled_another_way_finds_a_cut_off_accept(made, tmp_path, monkeypatch):
    _ok("trial", "accept", "t")
    new = _look(made, times=False)
    writes = _fourier("trial", "undo")[2]
    (tmp_path / "link").symlink_to(made / "home")
    for n in range(writes, 0, -1):
        _fourier("trial", "accept", "t", die=n)
        if journal.going():
            break
        if _look(made, times=False) == new:
            _ok("trial", "undo")
    monkeypatch.setenv("FOURIER_HOME", str(tmp_path / "link"))
    _ok("trial", "finish")
    assert _look(made, times=False) == new
    monkeypatch.setenv("FOURIER_HOME", str(made / "M/../home"))
    _ok("trial", "undo")
    _ok("trial", "accept", "t")


def test_a_damaged_copy_isnt_put_back(made):
    _ok("trial", "accept", "t")
    next((made / "home/accepts").glob("*/old/0")).write_bytes(b"?")
    _refused(made, "trial", "undo", why="isn't whole")


def test_settings_that_cant_be_edited_in_place_stop_it(made, tmp_path, capsys):
    p = tmp_path / "c.toml"
    p.write_text("library = ['x']\n")
    assert A._edited(p, ["CLASSIC_BREAK_RE=a b"]) == "library = ['x']\n\n[advanced]\nCLASSIC_BREAK_RE = \"a b\"\n"
    p.write_text('[advanced]\nDRUM_MACHINES_EXTRA = [\n  ["a", 1],\n  ["b = c", 2]]\nX = 1\n')
    assert A._edited(p, ["DRUM_MACHINES_EXTRA=[]"]) == "[advanced]\nDRUM_MACHINES_EXTRA = []\nX = 1\n"
    p.write_text("advanced = {CLASSIC_BREAK_RE = 'x'}\n")
    with pytest.raises(SystemExit):
        A._edited(p, ["CLASSIC_BREAK_RE=a"])
    assert "can't be put in" in capsys.readouterr().out


def test_nothing_without_an_accepts_own_mark_is_deleted(made):
    mine = [made / p for p in ("home/accepts/kept by hand/library.db", "home/accepts/other/journal.json", "home/accepts/notes.txt")]
    for p in mine:
        _put(p, '{"home": "/another"}')
    _ok("trial", "accept", "t")
    _ok("trial", "undo")
    _ok("trial", "accept", "t")
    assert all(p.read_text() == '{"home": "/another"}' for p in mine)
    _ok("trial", "undo")
    (made / "home-trials/t" / T.MARK).unlink()                      # (a folder no trial made isn't accepted)
    _refused(made, "trial", "accept", "t", why="there's no finished trial t")


def test_a_link_in_the_master_stops_it(made):
    (made / "M/KICKS/away").symlink_to(made / "lib")
    _refused(made, "trial", "accept", "t", why="is a link")


def test_an_update_of_the_master_never_writes_through_a_link(tmp_path):
    from fourier.cli.build import _sync_into
    from fourier.guards import UnsafePath
    new, old, out = tmp_path / "new", tmp_path / "old", tmp_path / "outside"
    for p in (new / "K/a/1.wav", out / "his.wav", new / "manifest.json"):
        _put(p, p.name)
    (old / "K").mkdir(parents=True)
    (old / "K/a").symlink_to(out)
    with pytest.raises(UnsafePath, match="is a link"):
        _sync_into(str(new), str(old))
    assert [p.name for p in out.iterdir()] == ["his.wav"]


@pytest.mark.acceptance("A43")
@pytest.mark.slow
def test_an_accepted_trial_is_what_the_next_build_finds_and_undo_goes_back(tmp_path):
    """On the demo with an answer log: a trial, a rating given after it, accept, a build that changes nothing but that, and undo."""
    demo = tmp_path / "demo"
    env = {**{k: v for k, v in os.environ.items() if not k.startswith("FOURIER_") or k == "FOURIER_RUNS_DIR"},
           "PYTHONPATH": str(Path(__file__).resolve().parents[1] / "src"), "COLUMNS": "200"}

    def run(*args):
        r = run_child([sys.executable, *args], env=env, cwd=tmp_path)
        assert r.returncode == 0, r.stdout + r.stderr
        return r.stdout
    fourier = lambda *a: run("-m", "fourier", *a)     # noqa: E731
    picks = lambda: {c: sorted((e["src"], e["out"], e["out_md5"]) for e in m["entries"]) for k in ("categories", "sets")     # noqa: E731
                     for c, m in json.loads((demo / "master/manifest.json").read_text())[k].items()}
    look = lambda: {p: p.read_bytes() for d in ("home/builds", "home/why", "home/library.db", "home/clap_index.npz", "master", "demo.toml")     # noqa: E731
                    for p in ([demo / d] if (demo / d).is_file() else (demo / d).rglob("*")) if p.is_file()}
    fourier("demo", "--dir", str(demo))
    env.update(FOURIER_HOME=str(demo / "home"), FOURIER_CONFIG=str(demo / "demo.toml"))
    (demo / "home/answers").mkdir()
    run("-c", "from fourier.packs import answers as A; A._append([A._line('kinds', {}, {'right': {}, 'names': {}})]); A.catch_up()")
    first, before = picks(), look()
    fourier("trial", "one", "--set", "NEVER_IN={'*' = 'Single Cycle'}")
    gone = os.path.basename(first["SNARES"][1][0])
    fourier("review", "rate", gone, "1")
    assert "uses the 1 answer given since" in fourier("trial", "accept", "one")
    accepted = picks()
    assert not accepted.get("WAVES") and accepted["KICKS"] == first["KICKS"] and '"*" = "Single Cycle"' in (demo / "demo.toml").read_text()
    fourier("trial", "undo")
    assert look() == before
    fourier("trial", "accept", "one")
    fourier("build")
    built = picks()
    assert {c for c in built if built[c] != accepted[c]} == {"SNARES", "KITS"} and not any(gone in e[0] for e in built["SNARES"])

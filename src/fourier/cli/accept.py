"""fourier trial accept, undo and finish: a trial's build in place of yours, and back.

An accept changes files all over the home, your settings and the master, and a cut in the middle must never leave a mixture. So

  1. checks that nothing the trial started from has changed (base.json), and that it loses no like;
  2. puts a copy of every new file in <home>/accepts/<id>/new and of every old one in old/, the two masters among them;
  3. writes journal.py's file, "going": from here on the home counts as the new one;
  4. puts the new files in place, the master with the build's own _sync_into. Each step can be done again;
  5. writes "done".

Cut off before 3, nothing has changed. After it, the next command does 4 and 5 again (finish), and `undo` puts old/ in place
the same way instead. An undo of a finished accept is that too: one is kept, until the next accept.

The answer logs are never in it. Nothing here replaces them, so you can rate at any time, and the next command that reads your ratings works
them out again, as always.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import sqlite3
import subprocess
import time
import tomllib
from contextlib import contextmanager, suppress
from pathlib import Path
from typing import NoReturn

from .. import journal, places
from ..digest import md5_file
from ..guards import LIVE_INFO, UnsafePath, check_master_contents, rmtree_own, unknown_master_files
from ._app import hold_home
from .trial import MARK, WORDS, _clone, _files, _has_files, _home, _in_home, _lost, _manifest, _mark, _n, _not_filed, _ratings, _save, _say, _sha, _stop, _swapped, _toml, _with

NEEDS = "accept needs the answer log, so that no answer is lost, and this home has none yet. Rate one sound first"


def accept(ctx, name) -> None:
    """Puts a finished trial in place."""
    from ..packs import answers
    from .build import pending_swap
    home, master = _home(), Path(places.master_dir())
    hold_home(ctx, outputs=(str(master),))
    at = Path(str(home) + "-trials") / name
    if not (at / "report.md").exists() or not (at / MARK).exists() or (at / MARK).read_text() != _mark(name):
        _stop(f"there's no finished trial {name}" + ("" if name in WORDS else f". `fourier trial {name}` makes one"))
    if not answers.on():
        _stop(NEEDS)
    base = json.loads((at / "base.json").read_text())
    if not _same(base["home"], home) or not _same(base["master"], master):
        _stop(f"the trial {name} is of another home or master, {base['home']} and {base['master']}. Run one here, under another name")
    home, master = Path(base["home"]), Path(base["master"])                 # (as the trial spelled them, on a disk that ignores case)
    _has_files(base["set"], base["overlay_from"], base["config"], base["overlay"])
    if link := next((p for p in [home / "accepts", *master.rglob("*")] if p.is_symlink()), None):
        _stop(f"{link} is a link, and an accept would write through it. Move it out")
    now = _unchanged(home, master, base["files"], base["sha256"], at / "before.json", "the trial started, and accepting it would lose that", "Run the trial again under another name")
    _only_ours(master)
    if pending_swap(str(master)):
        _stop(f"the last build was cut off as it was put in place at {master}. `fourier build` finishes it")
    _keeps_likes(at)
    _say(f"Copying what changes to {home / 'accepts'}...")
    d = home / "accepts" / f"{time.strftime('%Y%m%dT%H%M%S')}-{os.getpid()}"
    d.mkdir(parents=True)
    (d / "journal.json").write_text(json.dumps({"home": str(home)}))        # (our mark, first of all: _drop)
    try:
        doc = _staged(home, master, at, base, d, name)
        os.sync()
        _keeps_likes(at)                        # (an answer given while the copies were made)
        with _database_alone(home / "library.db"):
            _still(now, home, master)
            journal.write({"v": journal.VERSION, "id": d.name, "kind": "accept", "stage": "going"})
            _put_files(doc, d, "new")
    except (OSError, subprocess.CalledProcessError) as e:
        if journal.going():
            _not_finished("accept", e)
        _drop(d)
        _stop(f"the copies couldn't be made ({str(e)[:300]}). Nothing was changed. Put that right, then try again")
    except BaseException:
        if not journal.going():
            _drop(d)
        raise
    _finish()
    for old in (home / "accepts").glob("*"):                # (one undo is kept)
        if old != d:
            _clean(lambda old=old: _drop(old), old)
    _say(f"The trial {name} is in place at {master}. `fourier trial undo` goes back.")
    answers.catch_up()
    knew = {r["id"] for r in answers.scan(str(at / "home/answers/log.jsonl"))[0]}
    if given := sum(r["id"] not in knew and r["act"] not in ("now", "kinds", "list") for r in answers.check()):
        _say(f"Your next build uses the {_n(given, 'answer')} given since it started.")
    lost, wrong = _by_your_answers(at)          # (what you said after the last check, as this began)
    if lost:
        _say("You answered these just now, and this version doesn't have them where you want them. The next build places a 4:\n" + _list(lost))
    if wrong:
        _say("This version doesn't have these where you filed them. `fourier trial undo` goes back, and a new trial starts from your "
             "answers as they are now:\n" + _list(wrong))


def _staged(home: Path, master: Path, at: Path, base, d: Path, name) -> dict:
    """Step 2: both versions of everything that changes, in d, and the journal that says which is which."""
    for side in ("new", "old"):
        (d / side).mkdir()
    files = []
    for live, new in _changes(home, master, at, base, d).items():
        i = str(len(files))
        for src, side in ((new, "new"), (live, "old")):
            if src and os.path.exists(src):
                _clone(src, d / side / i)
        files.append({"live": str(live), **{s: _sha(d / s / i) if (d / s / i).exists() else None for s in ("new", "old")}})
    _clone(at / "master", d / "new/master")
    _clone(master, d / "old/master")
    _carry_live_tags(master, d / "new/master", base["files"])
    _say_right_home(d / "new/master/CHANGELOG.md", at / "home", home)
    doc = {"home": str(home), "master": str(master), "trial": name, "files": files, "kept": _sizes(d / "old/master")}
    _save(d / "journal.json", json.dumps(doc))
    return doc


def undo(ctx) -> None:
    """Puts back what the last accept replaced, or what one that was cut off has replaced so far."""
    from ..db.session import read_only
    from ..packs import answers
    p = journal.read()
    if not p or p["kind"] == "undo" and p["stage"] == "done":
        _stop("there's no accept to undo: `fourier trial accept NAME` puts a trial in place")
    d, doc = _opened(p)
    hold_home(ctx, outputs=(doc["master"],))
    if journal.read() != p:
        _stop("another command has just changed this. Run it again")
    if p["stage"] == "done":
        _unchanged(Path(doc["home"]), Path(doc["master"]), doc["after"], {f["live"]: f["new"] for f in doc["files"] if f["new"] and "/clap_index." not in f["live"]}, d / "new.json",
                   "the accept, and going back would lose that", f"Your last version's files are in {d / 'old'}, if you need one")
        _only_ours(Path(doc["master"]))
    now = _files(Path(doc["home"]), Path(doc["master"]))
    if p["kind"] == "accept":
        broken = [f["live"] for i, f in enumerate(doc["files"]) if f["old"] and (not (d / "old" / str(i)).exists() or _sha(d / "old" / str(i)) != f["old"])]
        if broken or _sizes(d / "old/master") != doc["kept"]:
            _stop(f"the copy of your last version in {d / 'old'} isn't whole ({(broken or ['its master'])[0]}), so it can't be put back. Put that file right from a backup, then try again")
        back = {**p, "kind": "undo", "stage": "going"}
        try:
            if p["stage"] == "going":           # (the database may be half of a pair now: nothing may open it)
                journal.write(back)
            else:
                _carry_live_tags(Path(doc["master"]), d / "old/master", doc["after"])
                with _database_alone(Path(doc["home"]) / "library.db"):
                    _still(now, Path(doc["home"]), Path(doc["master"]))
                    os.sync()
                    journal.write(back)
                    _put_files(doc, d, "old")
        except (OSError, subprocess.CalledProcessError) as e:
            _not_finished("undo", e)
    theirs = _manifest(d / "new.json") if p["stage"] == "done" else None
    _finish()
    _say(f"Your last version is back at {doc['master']}. The trial {doc['trial']} can be accepted again.")
    if answers.on():
        answers.catch_up()
    if theirs and answers.on():
        read_only()                             # (so the database stays the file that came back)
        if lost := _lost(theirs, _manifest(Path(doc["master"])), *_ratings(answers.check()), None):
            _say("You rated these, and only the trial had them. The next build places a 4:\n" + _list(lost))


def finish(ctx) -> None:
    """Finishes an accept or undo that was cut off."""
    if not (p := journal.going()):
        _say("No accept or undo was cut off.")
        return
    _d, doc = _opened(p)
    hold_home(ctx, outputs=(doc["master"],))
    if journal.going():                         # (or another command has just finished it)
        _finish()
        _say(f"The {p['kind']} that was cut off is finished.")


def _not_finished(kind, e) -> NoReturn:
    _stop(f"the {kind} isn't finished ({e}), so your files are of two versions now. Put that right, and the next `fourier` command finishes it"
          + (", or `fourier trial undo` goes back" if kind == "accept" else ""))


def _opened(p) -> tuple[Path, dict]:
    d = _home() / "accepts" / p["id"]
    if not _ours(d):
        _stop(f"{d}, which holds the {p['kind']}'s copies, isn't there or isn't this home's. Put it back from a backup, then try again")
    return d, json.loads((d / "journal.json").read_text())


def _same(a, b) -> bool:
    return os.path.exists(a) and os.path.exists(b) and os.path.samefile(a, b)


def _ours(d: Path) -> bool:
    """Whether an accept of this home made this folder: its journal says so."""
    try:
        return not d.is_symlink() and not d.parent.is_symlink() and _same(json.loads((d / "journal.json").read_text())["home"], _home())
    except (OSError, ValueError, KeyError, TypeError):
        return False


def _drop(d: Path) -> None:
    """Removes an accept's copies, its mark last. A folder no accept made stays."""
    if _ours(d):
        for n in ("new", "old"):
            if (d / n).is_dir():
                rmtree_own(d / n)
        for n in ("fourier.toml", "new.json", "journal.json"):
            (d / n).unlink(missing_ok=True)
        if not any(d.iterdir()):
            d.rmdir()


def _finish() -> None:
    """Steps 4 and 5, from wherever they stopped."""
    from .build import _sync_into
    p = journal.read()
    assert p
    d, doc = _opened(p)
    side, master = "new" if p["kind"] == "accept" else "old", doc["master"]
    try:
        _put_files(doc, d, side)                # (again, after _database_alone: as it lets go, SQLite may remove the -wal beside the database)
        check_master_contents(master, also=(d / "old/master", d / "new/master"))
        _sync_into(str(d / side / "master"), master)
    except (OSError, UnsafePath, subprocess.CalledProcessError) as e:
        _not_finished(p["kind"], e)
    places.reset()
    if side == "new":
        doc["after"] = _files(Path(doc["home"]), Path(master))
        shutil.copyfile(Path(master) / "manifest.json", d / "new.json")
        _save(d / "journal.json", json.dumps(doc))
    os.sync()
    journal.write({**p, "stage": "done"})
    _clean(lambda: rmtree_own(d / "new") if side == "new" else _drop(d), d)


def _clean(remove, d: Path) -> None:
    """Removes copies nobody needs any more. What's done stays done when that fails."""
    try:
        remove()
    except OSError as e:
        _say(f"Some copies in {d} couldn't be removed ({e}). Nothing needs them: delete that folder when you can.")


def _put_files(doc, d: Path, side) -> None:
    for i, f in enumerate(doc["files"]):
        live = Path(f["live"])
        if live.name == "library.db":           # (what another program's write-ahead log holds belongs to the file that goes)
            for s in ("-wal", "-shm"):
                live.with_name(live.name + s).unlink(missing_ok=True)
        part = live.with_name(f".{live.name}.fourier-accept")
        part.unlink(missing_ok=True)            # (one a cut left, which going back has no file for)
        if f[side]:
            live.parent.mkdir(parents=True, exist_ok=True)
            _clone(d / side / str(i), part)
            os.replace(part, live)
        else:
            live.unlink(missing_ok=True)


def _changes(home: Path, master: Path, at: Path, base, d: Path) -> dict:
    """{a live file: the file that takes its place, or None to remove it}, the master's aside."""
    from ..packs import why_log
    new = at / "home"
    db = sqlite3.connect(new / "library.db")
    try:
        db.execute("PRAGMA wal_checkpoint(TRUNCATE)")       # (all of it in one file)
    finally:
        db.close()
    # (the -wal too: what a killed scan had saved may be only there, and undo brings back the pair)
    out: dict = {home / n: new / n for n in ("library.db", "library.db-wal")}
    for top in (home, new):
        out.update({home / p.name: new / p.name for p in top.glob("clap_index.*")})
    with _in_home(at):
        theirs = why_log.folder(at / "master")
    for top in (ours := why_log.folder(master), theirs):
        out.update({ours / p.relative_to(top): theirs / p.relative_to(top) for p in top.rglob("*") if p.is_file()})
    out.update({home / "builds" / p.name: p for p in (new / "builds").iterdir() if not (home / "builds" / p.name).exists()})
    if base["overlay_from"]:
        out[Path(base["overlay"])] = at / "overlay.yaml"
    if base["set"]:
        (d / "fourier.toml").write_text(_edited(Path(base["config"]), base["set"]))
        out[Path(base["config"])] = d / "fourier.toml"
    return {live: p if p.exists() else None for live, p in out.items()}


def _edited(config: Path, sets) -> str:
    """Your fourier.toml with the trial's settings under [advanced], and every other line as you wrote it."""
    text = config.read_text()
    want = _with(tomllib.loads(text), sets)
    lines, names = text.splitlines(), {s.partition("=")[0].strip().rpartition(".")[2] for s in sets}
    added = [f"{n} = {_toml(want['advanced'][n])}" for n in sorted(names)]
    i = 0
    while i < len(lines):
        m = re.match(r'\s*"?(?:\w+\.)?(\w+)"?\s*=', lines[i])
        if m and m[1] in names:
            j = next((j for j in range(i + 1, len(lines) + 1) if _parses("\n".join(lines[i:j]))), i + 1)
            del lines[i:j]
        else:
            i += 1
    at = next((i for i, ln in enumerate(lines) if re.match(r"\s*\[advanced\]", ln)), None)
    lines = [*lines, "", "[advanced]", *added] if at is None else [*lines[:at + 1], *added, *lines[at + 1:]]
    new = "\n".join(lines) + "\n"
    if not _parses(new) or tomllib.loads(new) != want:
        _stop(f"the trial's settings can't be put in {config} by themselves. Under [advanced] there, set these, then try again "
              f"without --set:\n" + "\n".join(added))
    return new


def _parses(text) -> bool:
    try:
        tomllib.loads(text)
    except tomllib.TOMLDecodeError:
        return False
    return True


def _sizes(top: Path) -> dict:
    """The size and time of every file in a master's copy, Live's sidecars (_carry_live_tags may add to those) and Finder's files aside."""
    return {str(p.relative_to(top)): [(st := p.stat()).st_size, st.st_mtime_ns] for p in sorted(top.rglob("*")) if p.is_file() and p.name != ".DS_Store" and LIVE_INFO not in p.parts}


def _unchanged(home: Path, master: Path, was: dict, sums: dict, manifest: Path, since, then) -> dict:
    """Stops when a state file, a setting or a sound isn't what it was: was has their sizes and times, sums the checksums of all but the
    sounds, which the manifest has. A new time alone is no change. Live's sidecars are carried over instead."""
    now = _files(home, master)
    made = {master / c / e["out"]: e.get("out_md5") for k in ("categories", "sets") for c, m in (_manifest(manifest).get(k) or {}).items() for e in m["entries"]}

    def same(p):
        if p not in now or p not in was or now[p][0] != was[p][0]:
            return False
        return _sha(p) == sums[p] if p in sums else bool(made.get(Path(p))) and md5_file(p) == made[Path(p)]
    changed = [p for p in now.keys() | was.keys() if now.get(p) != was.get(p) and LIVE_INFO not in p and not same(p)]
    changed += [p for p in sums.keys() - was.keys() if not os.path.exists(p) or _sha(p) != sums[p]]       # (your settings)
    if changed:
        _stop(f"{min(changed)} has changed since {since}. Nothing was changed. {then}")
    return now


def _only_ours(master: Path) -> None:
    """Stops when the master holds a file of yours: the step that replaces it would stop on that half way."""
    if yours := unknown_master_files(master):
        _stop(f"{master / yours[0]} isn't Fourier's, and this would delete it. Nothing was changed. Move it out of the master, then try again")


def _still(was: dict, home: Path, master: Path) -> None:
    """Stops when something wrote while the copies were made."""
    now = _files(home, master)
    if changed := [p for p in now.keys() | was.keys() if now.get(p) != was.get(p)]:
        _stop(f"{min(changed)} changed while it was being copied. Nothing was changed: try again")


def _keeps_likes(at: Path) -> None:
    """Stops a trial that loses a like, by your answers as they are now."""
    from ..packs import answers
    answers.catch_up()
    if lost := _by_your_answers(at)[0]:
        _stop(f"it loses {_n(len(lost), 'sound')} you rated 4 or 3, moved or hold, and those never leave. Nothing was changed. Run the trial again "
              f"under another name, and it starts from your answers as they are now:\n{_list(lost)}")


def _by_your_answers(at: Path) -> tuple[list, list]:
    """(the likes a trial loses, the sounds it doesn't have where you filed them)."""
    from ..packs import answers
    rows = answers.check()                      # (your log, read against the library as the trial knows it)
    with _in_home(at):
        store, same, moved = _ratings(rows)
        old, new = _manifest(at / "before.json"), _manifest(at / "master")
        return _lost(old, new, store, same, moved, None), _not_filed(old, new, store, same, moved, set().union(*_swapped(at).values()))


def _list(lines) -> str:
    return "\n".join([*(f"- {x}" for x in lines[:10]), *([f"- and {len(lines) - 10:,} more"] if len(lines) > 10 else [])])


def _carry_live_tags(master: Path, into: Path, was: dict) -> None:
    """Live writes its tags into the master whenever it likes: the ones written since go into the version that takes its place."""
    from ..packs.ratings import live_tags, restore_live_tags
    now = _files(master, master)
    if any(now.get(p) != was.get(p) for p in {*now, *was} if LIVE_INFO in p):
        for p in [p for p in into.rglob(LIVE_INFO) if p.is_dir()]:      # (our copy's: every tag in the master comes along below)
            rmtree_own(p)
        restore_live_tags(live_tags(str(master), log=_say), str(into), log=_say)


def _say_right_home(changelog: Path, trial: Path, home: Path) -> None:
    if changelog.exists():
        changelog.write_text(changelog.read_text().replace(str(trial), str(home)))


@contextmanager
def _database_alone(db: Path):
    """Holds the database so that no other program has it open, or stops and says so: what one wrote to the old file would be lost.
    (Nothing in this block may open and close the file: that would drop SQLite's lock.)"""
    con = sqlite3.connect(db, timeout=2, isolation_level=None)
    try:
        try:
            con.execute("SELECT 1 FROM sqlite_master").fetchall()       # (one that starts out exclusive can't be let go: _let_go)
            con.execute("PRAGMA locking_mode=EXCLUSIVE")
            con.execute("BEGIN EXCLUSIVE")
        except sqlite3.OperationalError as e:
            _stop(f"another program has {db} open ({e}). Close it, then try again. Nothing was changed")
        yield
    except BaseException:
        if not journal.going():
            _let_go(con, db)
        raise
    finally:
        con.close()


def _let_go(con, db: Path) -> None:
    """Lets go of a database that stays. The last to close one writes its -wal into it, unless it can only read: so a reader closes after con.
    (Python 3.12 has a switch for this, SQLITE_DBCONFIG_NO_CKPT_ON_CLOSE.)"""
    with suppress(sqlite3.Error):
        if con.in_transaction:
            con.execute("ROLLBACK")
        con.execute("PRAGMA locking_mode=NORMAL")
        con.execute("SELECT 1 FROM sqlite_master").fetchall()
        reader = sqlite3.connect(f"{db.as_uri()}?mode=ro", uri=True)
        reader.execute("SELECT 1 FROM sqlite_master").fetchall()
        con.close()
        reader.close()

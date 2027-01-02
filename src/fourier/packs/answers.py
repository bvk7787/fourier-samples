"""One record of your answers: <home>/answers/log.jsonl, which your ratings are worked out from.

Lines are only added, and the later line wins. An undo is a line of its own. Each has its number (n), an id, a time (t),
who wrote it (by) and a checksum (sum), and says:

  on    the sound: {"sound": sha256 of the library file, "size", "path": as the database spells it}
  act   rate {"stars", "category", "does", "notes"?, "scope"?}   misfiled {"category", "target"?, "notes"?, "scope"?}
        misfiled {"category", "stars", "kind"} says two things: a score, and that the sound is another kind than the category's (today)
        right {"category", "notes"?}: it's filed right       hold, release, clear
        bar, unbar: from before today's stars, and count for nothing now
        pin {"verdict", "category"}: a 4 (or 3) from before the log, in the words of then (STARS)
        again {"stars", "category", "kind"?, "notes"?}: the same sound, asked a second time without saying so. It measures how
              steady your ratings are and counts for nothing else
        undo (undoes: a line's id)                 gone: you deleted the file       now {"sound", "size", "path"}: where Fourier found the file last, moved or changed
        import {slot: entry}: what a store held before the log
        kinds {"right", "names"}: how to read the listening apps' rows       list {"id", "draw"}: where a list came from

and, where it helps: heard (when you answered, if the line came later), from (lines it follows from, and goes with),
list and why (what asked you), row (the listening app's own line) and stored (the store's bookkeeping, under `ratings`,
or `taught` in an older line).

What stars do follows from their number, whoever wrote the line and whenever. `does` says it in the words an earlier Fourier
reads, and nothing here reads it. The listening apps still write <home>/annotations/log.jsonl; take_in adds their new rows here, and whatever
else writes an answer calls it first, so the later line is the later answer. The backup is a copy of the log in git:
`fourier review log --restore` puts one back.

The first answer in a new home starts the log. A build and every command that reads your ratings first takes in new rows and works the store
out again (catch_up): <home>/answers/ratings.json, which packs/ratings.py then reads.
"""
from __future__ import annotations

import contextlib
import fcntl
import functools
import hashlib
import json
import os
import re
import sqlite3
import time
import unicodedata
import uuid
from collections import defaultdict
from datetime import datetime

from .. import places
from ..ingest.importer import QUICK_BYTES
from ..paths import answers_mark, home_path, sqlite_uri
from . import manifests
from .curate_config import CATEGORIES, RENAMED_CATEGORIES
from .rules import renamed_category
from .state import Unreadable

ACTS = frozenset("rate misfiled right pin hold release bar unbar clear undo gone now import kinds list again".split())
GIVEN = frozenset("rate misfiled right pin hold release clear import".split())      # those you gave of a sound
DOES = {4: "pin", 3: "teach", 2: "teach", 1: "drop"}        # for a line's `does`, which an earlier Fourier needs
STARS = {"keep": 4, "good": 3, "fine": 2, "drop": 1}        # what ratings were called before they were stars (today)
SECTIONS = ("ratings", "misfiled", "held", "auto_misfiled")      # the store's, of those a line can import
JUDGED = {"ratings", "misfiled", "right", "moved_out"}      # what an answer says of a sound: these go together
GONE = "gone:"                      # starts the "sound" of a file nobody could read when it was rated
MISSING_MOST = 5                    # more rated files gone than this: the library is likely away


class Stop(Unreadable):
    """The log can't be used as it is. names: what's wrong, one string a problem."""

    def __init__(self, names):
        self.names = list(names)                # (args, for a pickled one, is the message: __reduce__)
        super().__init__("; ".join(self.names[:10]) + (f"; and {len(self.names) - 10:,} more" if len(self.names) > 10 else ""))

    def __reduce__(self):
        return type(self), (self.names,)


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _dump(x) -> str:
    return json.dumps(x, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _checksum(row) -> str:
    return sha(_dump({k: v for k, v in row.items() if k != "sum"}).encode())[:12]


def _secs(t) -> float:
    return datetime.fromisoformat(t).timestamp()


def _now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def _write(path, data: bytes) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path + ".tmp", "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(path + ".tmp", path)


def _read(path) -> bytes:
    try:
        with open(path, "rb") as f:
            return f.read()
    except FileNotFoundError:
        return b""
    except OSError as e:
        raise Stop([f"{path} can't be read ({e.strerror})"]) from e


def _path_in(line: bytes) -> str:
    """The sound a damaged line names, or ""."""
    m = re.search(rb'"path": ?("(?:[^"\\]|\\.)*")', line)
    try:
        return json.loads(m[1]) if m else ""
    except ValueError:
        return ""


def log_path() -> str:
    return str(home_path("answers", "log.jsonl"))


def store_path() -> str:
    """The ratings worked out from the log."""
    return str(home_path("answers", "ratings.json"))


def guesses_path() -> str:
    """The misfile detector's calls, from when Fourier still made them: {path: entry}. Builds follow them where you've said
    nothing. They aren't answers, so they aren't in the log."""
    return str(home_path("answers", "guesses.json"))


def on() -> bool:
    """Whether this home has its log yet."""
    return os.path.exists(log_path())


def there() -> None:
    """Stops in a home that has ratings, or had a log, and has no log now: nothing else says what you've rated."""
    if on():
        return
    if _marked()["lines"]:
        raise Unreadable(f"your answers, {log_path()}, are gone. Put a copy back with `fourier review log --restore`.")
    for p in (str(home_path("ratings.json")), store_path()):
        if os.path.exists(p):
            raise Unreadable(f"{p} holds ratings, and the answer log, {log_path()}, isn't there. Ratings are read only from the log: put "
                             "a copy of it back with `fourier review log --restore`. Nothing was changed.")


def app_log_path() -> str:
    return str(home_path("annotations", "log.jsonl"))


# ---- the log -------------------------------------------------------------------------------------------------
def scan(path=None):
    """(rows, problems [(line, why)], the next line's number). A damaged line is named, never raised."""
    return _scan(_read(path or log_path()))


def _scan(data: bytes):
    *lines, tail = data.split(b"\n")
    rows: list = []
    bad: list = []
    ids: set = set()
    shift = 0
    for n, line in enumerate(lines, 1):
        try:
            r = json.loads(line)
            if r["sum"] != _checksum(r):
                why = "its checksum is wrong"
            elif r["act"] not in ACTS:
                why = f"a kind this version doesn't know ({r['act']})"
            elif r["id"] in ids:
                why = "it's there twice"
            elif {r.get("undoes"), *r.get("from", ())} - {None} - ids:
                why = "it points at a line that isn't there"
            else:
                why = ""
        except (ValueError, KeyError, TypeError, AttributeError):
            why = "it can't be read"
        if why:
            bad.append((n, why + (f" ({p})" if (p := _path_in(line)) else "")))
            continue
        if r["n"] - n != shift:
            bad.append((n, f"it's numbered {r['n']}: lines before it are missing or extra"))
            shift = r["n"] - n
        ids.add(r["id"])
        rows.append(r)
    if tail:
        bad.append((len(lines) + 1, "it was cut short"))
    return rows, bad, len(lines) + shift + 1


@contextlib.contextmanager
def _locked():
    """Hold the log against other writers. The lock is a file of its own, because a restore replaces the log."""
    os.makedirs(os.path.dirname(log_path()), exist_ok=True)
    with open(log_path() + ".lock", "a") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        yield


def mark_path() -> str:
    return str(answers_mark())


def _set_mark(data: bytes) -> None:
    _write(mark_path(), _dump({"bytes": len(data), "lines": data.count(b"\n"), "sha": sha(data)}).encode())


def _marked() -> dict:
    try:
        return json.loads(_read(mark_path()) or b"null") or {"bytes": 0, "lines": 0, "sha": sha(b"")}
    except ValueError as e:
        raise Stop([f"{mark_path()}, which says how long the answer log was, can't be read. If the log is whole, delete it"]) from e


def _lost(data: bytes) -> str | None:
    """What the mark says is gone from the log, or None."""
    m = _marked()
    if sha(data[:m["bytes"]]) == m["sha"]:
        return None
    n = data.count(b"\n")
    return f"the log isn't the one last written: it had {m['lines']:,} lines and has {n:,}. Restore it from a backup"


def _text(r) -> bytes:
    return (_dump({**r, "sum": _checksum(r)}) + "\n").encode()


def _append(new) -> list:
    """Write these lines (without n and sum) at the end and move the mark. Call it holding the lock."""
    data = _read(log_path())
    lost = _lost(data)
    whole = data.rfind(b"\n") + 1
    n = _scan(data[:whole] if not lost else data)[2]
    if lost:                                    # (a lost line's number isn't given again, so a restore can count them)
        n = max(n, _marked()["lines"] + 1)
    out = [{**r, "n": n + i} for i, r in enumerate(new)]
    text = b"".join(_text(r) for r in out)
    os.makedirs(os.path.dirname(log_path()), exist_ok=True)
    with open(log_path(), "ab") as f:
        if not lost:
            f.truncate(whole)                   # (part of a line a crash cut short: it was never confirmed as saved)
        elif data[whole:]:
            f.write(b"\n")
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    if not lost:                                # (once lines are lost, the mark stays until a restore)
        _set_mark(data[:whole] + text)
    return out


def check() -> list:
    """The log's lines, or Stop: a damaged line, lines lost since the last write, or none at all. An end cut short counts as
    damage unless the mark says it was never confirmed."""
    data = _read(log_path())
    lost = _lost(data)
    rows, bad, _n = _scan(data[:data.rfind(b"\n") + 1] if _marked()["lines"] and not lost else data)
    names = [f"line {n} of the answers: {why}" for n, why in bad] + ([lost] if lost else [])
    if names or not rows:
        raise Stop([f"your answers, {log_path()}, can't be read whole", *(names or ["it's empty: restore it from a backup"])])
    return rows


def _line(act, on, is_, by="you", now=None, id=None, **more) -> dict:
    if act not in ACTS:
        raise ValueError(act)
    return {"v": 2, "id": id or f"{time.time_ns()}-{uuid.uuid4().hex[:6]}", "t": now or _now(), "by": by, "act": act,
            "on": on or {}, "is": dict(is_ or {}), **{k: v for k, v in more.items() if v is not None}}


def add(act, on=None, is_=None, **more) -> dict:
    """Add one line and return it. on: Files.subject(path). Damage elsewhere never stops an answer from being saved."""
    r = _line(act, on, is_, **more)
    if act == "rate":
        r["is"]["does"] = DOES[r["is"]["stars"]]
    with _locked():
        if "undoes" in r and r["undoes"] not in {x["id"] for x in scan()[0]}:
            raise ValueError(f"no line {r['undoes']}")
        return _append([r])[-1]


def restore(copy) -> tuple:
    """Put a copy of the log back, with the whole lines only the log has after it. The log as it was stays beside it, dated.
    Returns (lines brought back, lines neither has whole, a name for each damaged one of those)."""
    with open(copy, "rb") as f:
        theirs = f.read()
    ours, bad, _n = _scan(theirs)
    if bad or not ours:
        raise Stop([f"line {k} of {copy}: {why}" for k, why in bad] or [f"{copy} holds no answers"])
    with _locked():
        data = _read(log_path())
        whole = data if _lost(data) else data[:data.rfind(b"\n") + 1]       # (as in check)
        mine, _bad, after = _scan(whole)
        rows = _scan(theirs + whole)[0]         # (a line both have is there twice, and the second is left out)
        ids = {r["id"] for r in rows}
        lost = {*range(1, max(after, _marked()["lines"] + 1))} - {r["n"] for r in rows}
        names = []
        for k, line in enumerate(whole.split(b"\n"), 1):
            for part in re.split(rb'(?=\{"act":)', line):                    # (two lines can have run together)
                m = re.search(rb'"id":"([^"]+)"', part)
                if part and (m[1].decode(errors="replace") not in ids if m else lost):
                    names.append(f"line {k}: {_path_in(part) or 'nothing of it can be read'}")
        text = b"".join(_text({**r, "n": n}) for n, r in enumerate(rows, 1))
        if data:
            _write(log_path() + time.strftime(".before-restore-%Y%m%d-%H%M%S"), data)
        _write(log_path(), text)
        _set_mark(text)
        return len(ids - {r["id"] for r in mine}), len(lost), names


# ---- replay --------------------------------------------------------------------------------------------------
def undone(rows) -> set:
    """The ids of the lines that no longer count: undone, or following from one that is."""
    dead: set = set()
    for r in reversed(rows):                    # (an undo that was itself undone does nothing)
        if r["act"] == "undo" and r["id"] not in dead:
            dead.add(r["undoes"])
    for r in rows:
        if dead & set(r.get("from", ())):
            dead.add(r["id"])
    return dead


def replay(rows, find=lambda sound, size, path: (path, "there")) -> tuple:
    """What the log says: ({file: {section: entry}}, {(sound, path): (file, how, whether you deleted it)}). find: Files.find.

    Each file has the answers given to it, and the later one wins, whichever list or category it came
    from. Stars and where the sound belongs (misfiled, moved, filed right) are two things, and neither takes the other's place. moved_out keeps every
    category you said it doesn't belong in, whatever you said of it since, until a move or a filing puts it back there. When
    a file moves or goes, its answers are those of the file that holds its bytes now, in the order they were given. A file
    that changed keeps the answers to its old bytes, but they count as older than any to what it holds now. So does what a
    store held for a copy that has gone, beside what it held for the file itself.

    Each entry has the number of the line that said it (n), which says what came later."""
    seen = {(r["on"]["sound"], r["on"]["path"]): r["is"] for r in rows if r["act"] == "now"}

    def where(sound, size, path):
        file, how = find(sound, size, path)
        if how == "missing" and (now := seen.get((sound, path))):       # (it moved or changed once, and has again)
            then = find(now["sound"], now["size"], now["path"])
            if then[1] != "missing":
                return then[0], "moved" if (now["sound"], then[1]) in ((sound, "there"), (sound, "moved")) else "changed"
            file = now["path"]
        return file, how
    said = [r for r in rows if "path" in r["on"] and r["act"] != "now"]
    key = lambda r: (r["on"]["sound"], r["on"]["path"])      # noqa: E731
    place: dict = {}
    for r in said:
        if key(r) not in place:
            place[key(r)] = where(r["on"]["sound"], r["on"]["size"], r["on"]["path"])

    def order(r):
        how = place[key(r)][1]
        return how in ("there", "moved"), 2 if r["act"] != "import" else how == "there", r["n"]

    dead, files = undone(rows), defaultdict[str, dict](dict)
    right = next((r["is"]["right"] for r in reversed(rows) if r["act"] == "kinds"), {})
    for r in sorted((r for r in said if r["id"] not in dead), key=order):
        _apply(files[place[key(r)][0]], {**r, "is": today(r["act"], r["is"], r["on"]["path"], right)})
    return dict(files), {key(r): (*place[key(r)], r["act"] == "gone") for r in said if r["id"] not in dead}


def _place(kind, right) -> str | None:
    """The category a kind of sound belongs in, or None: the one whose kinds (right, the `kinds` line's) start with it, and name fewest others."""
    some = [(right[c].index(kind), len(right[c]), c) for c in CATEGORIES if kind in right.get(c, ())]
    return min(some, key=lambda x: x[:2])[2] if some else None


def today(act, is_, path, right=None) -> dict:
    """What a line says, in today's words: stars for the old verdicts (STARS), and today's name for each category that has been
    renamed or folded since. ratings.load_store reads an older store by it too: one that kept a file's stars in two places
    (`ratings` and `taught`), or its misfiled among them. right: the `kinds` line's {category: kinds}. Stars given with a kind that
    isn't the category's get their `place` by it: the category that kind belongs in."""
    if act == "import":
        new = {k: today("", e, path) for k, e in is_.items() if k != "barred"}
        taught, r = new.pop("taught", None), new.get("ratings")
        if r and r.pop("misfiled", None):
            new["misfiled"] = new.pop("ratings")
        if taught:                  # (the later stars, and a note on either)
            two = sorted((taught, new.get("ratings", taught)), key=lambda e: _secs(e.get("rated_at") or "1970-01-01T00:00:00+00:00"))
            new["ratings"] = {**{k: v for e in two for k, v in e.items() if k == "notes"}, **two[-1]}
        return new
    stars = {"stars": STARS[is_["verdict"]]} if is_.get("verdict") in STARS else {"misfiled": True} if "verdict" in is_ else {}
    is_ = {**{k: v for k, v in is_.items() if k != "verdict"}, **stars}
    if act == "misfiled" and "stars" in is_:
        is_["place"] = _place(is_.get("kind"), right or {})
    return {**is_, **{k: renamed_category(is_[k], path, is_.get("stars") == 4 or k == "target") for k in ("category", "target", "other")
                      if is_.get(k) in RENAMED_CATEGORIES}}


def _apply(me, r) -> None:
    """One line's effect on its file's entries."""
    act, is_, stored = r["act"], r["is"], r.get("stored") or {}
    cat, when = is_.get("category"), r.get("heard") or r["t"]
    noted: list = []                            # what this line replaces that has a note

    def drop(section, if_=lambda e: True):
        if section in me and if_(me[section]):
            gone = me.pop(section)
            noted.extend([gone] if gone.get("notes") else [])

    here = lambda e: e.get("category") == cat

    def moved(out=None, back=None):
        """It doesn't belong in the category out, and does in back."""
        was = me.pop("moved_out", {})
        now = {*was.get("categories", ()), out} - {back, None}
        if now:                                 # (n: the last line that moved it out)
            me["moved_out"] = {"categories": sorted(now), "n": r["n"] if out else was["n"], "hash": r["on"]["sound"][:16]}

    def entry(section, **said):
        # (the note of an answer goes on to the one that replaces it, unless that has one, or says "" for none)
        notes = is_["notes"] if "notes" in is_ else max(noted, key=lambda e: e["n"], default={}).get("notes")
        out = {"category": cat, **said, "rated_at": when, **stored.get(section, stored.get("taught", {})), "n": r["n"], "hash": r["on"]["sound"][:16]}
        return {**out, "notes": notes} if notes else out

    def rating(**said):                         # with the bookkeeping ratings.set_ratings stores
        base = {"family": None, "out": None, "master": "manual", "source": "listen", "via": None}
        return {**base, **entry("ratings", **said), **({"scope": "set"} if is_.get("scope") == "set" else {})}

    if act == "import":
        if JUDGED & is_.keys():
            for section in JUDGED:
                me.pop(section, None)
        me.update({s: {**e, "n": r["n"], "hash": r["on"]["sound"][:16]} for s, e in is_.items() if s in SECTIONS})     # (older ones have Live's too)
        if is_.get("misfiled"):
            moved(out=is_["misfiled"]["category"])
    elif act in ("rate", "pin"):
        drop("ratings")
        # (stars say whether a sound is in, and never where: what you moved goes there, and is out of where you called it misfiled)
        at = me.get("misfiled", {}).get("target", cat)
        me["ratings"] = rating(stars=is_["stars"], category=None if at in me.get("moved_out", {}).get("categories", ()) else at)
    elif act == "misfiled":
        # (this says where the sound belongs, and the stars say whether it's in: a move takes them along)
        star, was = is_.get("stars"), me.get("misfiled", {}).get("target")
        target = is_.get("target") or (was if was != cat and not is_.get("place") else None)     # (one that names no place leaves the last move)
        to = target or is_.get("place")
        drop("misfiled")
        drop("right", lambda e: here(e) or to)
        if star:
            drop("ratings")
        me["misfiled"] = rating(**({"target": target} if target else {}))
        if star:
            me["ratings"] = rating(stars=star, category=to)
        elif "ratings" in me and (to or here(me["ratings"])):
            me["ratings"] = {**me["ratings"], "category": to}
        if is_.get("place"):
            me["right"] = entry("right", category=to)
        moved(out=cat, back=to)
    elif act == "right":
        drop("misfiled", lambda e: here(e) or e.get("target") not in (None, cat))
        drop("right")
        me["right"] = entry("right")
        moved(back=cat)
    elif act == "hold":
        me["held"] = {"since": when, **stored.get("held", {}), "n": r["n"], "hash": r["on"]["sound"][:16],
                      **({"notes": is_["notes"]} if is_.get("notes") else {})}
    elif act == "release":
        drop("held")
    elif act == "clear":
        for section in ("ratings", "misfiled", "right", "moved_out"):
            drop(section)


# ---- which file a sound is ------------------------------------------------------------------------------------
class Files:
    """The library's files by their whole contents. Hashes are kept by path, size and time, so a file is read once."""

    def __init__(self):
        self.cache = str(home_path("cache", "answers", "hashes.json"))
        try:
            self.known: dict = dict(json.loads(_read(self.cache) or b"{}"))
        except (ValueError, TypeError):         # (it's made again)
            self.known = {}
        db = home_path("library.db")
        if not db.exists():
            raise Stop([f"there's no library database at {db}: `fourier tools scan` makes it"])
        self._db = sqlite3.connect(sqlite_uri(db, mode="ro"), uri=True)

    def hashed(self, path):
        """(sha256, size) of the file there, or None."""
        try:
            st = os.stat(path)
        except OSError:
            return None
        k = self.known.get(path)
        if not k or k[:2] != [st.st_size, st.st_mtime_ns]:
            with open(path, "rb") as f:
                k = self.known[path] = [st.st_size, st.st_mtime_ns, hashlib.file_digest(f, "sha256").hexdigest()]
        return k[2], k[0]

    def close(self) -> None:
        self._db.close()

    def save(self) -> None:
        _write(self.cache, _dump(self.known).encode())

    def library_path(self, path) -> str:
        """The library file a path means, whole or from inside the library, spelled as in the database. ValueError for any
        other file, such as a render or one in the master."""
        forms = [unicodedata.normalize(f, path) for f in ("NFC", "NFD")]
        got = self._db.execute("SELECT path FROM samples WHERE path IN (?, ?) OR rel_path IN (?, ?)", (*forms, *forms)).fetchall()
        if len(got) != 1:
            raise ValueError(f"{path} isn't a scanned file of the library" if not got else f"{len(got)} library files are called {path}")
        return got[0][0]

    def subject(self, path) -> dict:
        """What a line about the sound at this path says it's on."""
        path = self.library_path(path)
        got = self.hashed(path)
        if not got:
            raise ValueError(f"{path} isn't on the disk")
        return {"sound": got[0], "size": got[1], "path": path}

    def subject_or_gone(self, path, last=None) -> dict:
        """subject, also for a file that isn't there: as an earlier line had it (last), as the file that holds what the scan
        read there, or by its path alone. That one matches no sound and is named (make) until you rate it where it is now."""
        try:
            return self.subject(path)
        except ValueError:
            if last:
                return last
        for (said,) in self._db.execute("SELECT file_hash FROM samples WHERE path = ?", (path,)).fetchall():
            if on := self._holding(said):
                return on
        return {"sound": GONE + path, "size": 0, "path": path}

    def _holding(self, said) -> dict | None:
        """The file there now whose bytes have this hash of the scan's."""
        for (p,) in self._db.execute("SELECT path FROM samples WHERE file_hash = ? ORDER BY path", (said,)):
            if said and (got := self.hashed(p)) and got[0][:16] == said:
                return {"sound": got[0], "size": got[1], "path": p}
        return None

    def heard(self, row) -> dict:
        """What a line about an app's row is on: the file that still holds what you heard, there or where it's gone since.
        ValueError when none does. The row has the scan's hash: the file's, or in an older scan that of its first 8 KB."""
        said, at, why = row.get("hash") or "", None, ""
        try:
            at = self.subject(row["path"])
        except ValueError as e:
            why = str(e)
        if at and at["sound"][:16] == said:
            return at
        if on := self._holding(said):
            return on
        if at:
            with open(at["path"], "rb") as f:
                quick = sha(f.read(QUICK_BYTES))[:16]
            if said not in ("", quick) or int(os.stat(at["path"]).st_mtime) > _secs(row["t"]):
                raise ValueError("the file has changed since you rated it: rate it again")
            return at
        raise ValueError(why + ": scan the library, or rate it again")

    def find(self, sound, size, path):
        """(path, how) of a sound now. how: there; moved, to a file with its bytes (the same name first); changed: other
        bytes are at its path; missing."""
        at = self.hashed(path)
        if at and at[0] == sound:
            return path, "there"
        name = os.path.basename(path).lower()
        same = [p for (p,) in self._db.execute("SELECT path FROM samples WHERE file_size_bytes = ?", (size,))]
        for p in sorted(same, key=lambda p: (os.path.basename(p).lower() != name, p)):
            if (self.hashed(p) or ("",))[0] == sound:
                return p, "moved"
        return path, "changed" if at else "missing"


# ---- the ratings, worked out ---------------------------------------------------------------------------------
def make(rows, files):
    """(the store, {"changed", "missing", "moved", "gone", "lost": paths}). lost: rated under a name nothing is found by. The store has the sections ratings.py reads. A sound whose bytes changed keeps its answers until you rate it again, and so does one that's missing."""
    rows = [r for r in rows if r["act"] != "again"]
    now, at = replay(rows, files.find)
    told: dict = {k: [] for k in ("changed", "missing", "moved", "gone", "lost", "now")}
    dead = undone(rows)
    last = {(r["on"]["sound"], r["on"]["path"]): r for r in rows if "path" in r["on"] and r["act"] != "now" and r["id"] not in dead}
    for (sound, path), (file, how, gone) in at.items():
        # (also a rating of what a changed file held before, given after one of what it holds now: that one counts)
        late = how == "changed" and (r := last[sound, path])["act"] in ("rate", "misfiled") and r["n"] > max((e["n"] for e in now[file].values()), default=0)
        if how != "there" and (late or any(e["hash"] == sound[:16] for e in now[file].values())):
            told["gone" if how == "missing" and gone else "lost" if how == "missing" and sound.startswith(GONE) else how].append(path)
        if how in ("moved", "changed") and (got := files.hashed(file)):
            told["now"].append(((sound, path), {"sound": got[0], "size": got[1], "path": file}))
    out: dict = {"version": 1, **{k: {} for k in (*SECTIONS, "right", "moved_out")}}
    for file, entries in now.items():
        for k, e in entries.items():
            out[k][file] = e                    # (with n: replay)
    if (guessed := guesses()) is not None:
        out["auto_misfiled"], told["guesses"] = {}, {}
        for path, g in guessed.items():         # (a guess follows its file, as an answer does)
            on = g.get("on") or {}
            file, how = files.find(on["sound"], on["size"], path) if on else (path, "")
            out["auto_misfiled"][file] = {**{k: v for k, v in g.items() if k != "on"}, "hash": on.get("sound", "")[:16]}
            got = files.hashed(file) if how in ("moved", "changed") else None
            told["guesses"][file] = {**g, "on": {"sound": got[0], "size": got[1], "path": file}} if got else g
        if told["guesses"] == guessed:
            told["guesses"] = {}
    return out, told


def guesses() -> dict | None:
    """The detector's guesses (keep_guesses), or None: there's no file of them."""
    data = _read(guesses_path())
    try:
        if not data:
            return None
        got = json.loads(data)
        if not all(isinstance(g, dict) for g in got.values()):
            raise ValueError("it isn't a list of sounds")
        return got
    except (ValueError, AttributeError) as e:
        raise Stop([f"the detector's guesses, {guesses_path()}, can't be read ({e}): delete the file, or put back a good copy"]) from e


def keep_guesses(entries, files=None) -> None:
    """The detector's guesses from now on: {path: entry}. Each keeps its file's whole hash, to follow it."""
    files = files or Files()
    _write(guesses_path(), _dump({p: {**{k: v for k, v in e.items() if k != "hash"}, "on": files.subject_or_gone(p)} for p, e in entries.items()}).encode())
    files.save()


def _library_away() -> None:
    away = [(r, places.root_state(r)) for r in places.library_roots()]
    if names := [f"the library folder {r} is {s}" for r, s in away if s]:
        raise Stop(names)


@functools.cache
def made_by() -> str:
    """Which version of this file worked the ratings out: it says what a line means, so another version's ratings may not be this one's."""
    with open(__file__, "rb") as f:
        return sha(f.read())[:16]


def work_out_again() -> dict:
    """The store, worked out from the log as it is (work_out)."""
    files = Files()
    try:
        return work_out(files)[0]
    finally:
        files.close()


def work_out(files=None, deleted=False):
    """The store worked out from the log, saved beside it (store_path), and what to tell (make). Stop when
    the log is damaged or shorter than it was, the library is away, or more than MISSING_MOST rated files are gone, unless
    you say you deleted them."""
    files = files or Files()
    with _locked():
        rows = check()
        _library_away()
        out, told = make(rows, files)
        out["made_by"] = made_by()
        on = {(r["on"]["sound"], r["on"]["path"]): r["on"] for r in rows if "path" in r["on"]}
        seen = {(r["on"]["sound"], r["on"]["path"]): r["is"] for r in rows if r["act"] == "now"}
        if new := [_line("now", on[k], is_, by="fourier") for k, is_ in told["now"] if seen.get(k) != is_]:
            _append(new)
        if told.get("guesses"):                 # (where they are now, to follow the file from there)
            _write(guesses_path(), _dump(told["guesses"]).encode())
        if deleted:
            on = {r["on"]["path"]: r["on"] for r in rows if "path" in r["on"]}
            _append([_line("gone", on[p], {}) for p in told["missing"]])
        elif len(told["missing"]) > MISSING_MOST:
            raise Stop([f"{len(told['missing'])} rated files are missing"] + [f"missing: {p}" for p in told["missing"]])
        _write(store_path(), json.dumps(out, indent=1, sort_keys=True).encode())
        files.save()
    return out, told


def catch_up(deleted=False) -> tuple:
    """Take in the apps' new rows and work the ratings out: (take_in's answer, what work_out has to tell)."""
    files = Files()
    try:
        return take_in(files), work_out(files, deleted)[1]
    finally:
        files.close()                           # (an accept needs the database to itself right after)


def record(said) -> None:
    """Add answers given to Fourier itself, after the apps' new rows, and work the ratings out: [(act, path, is_, stored)],
    and with a hash after them what's said is of the sound that had it, not of what the file holds since."""
    files = Files()
    take_in(files)
    with _locked():
        last, was = {}, {}
        for r in check():
            if "path" in r["on"]:
                last[r["on"]["path"]] = r["on"]
                was[r["on"]["sound"][:16]] = r["on"]
        on = lambda path, hash=None: {**was[hash], "path": path} if hash in was else files.subject_or_gone(path, last.get(path))     # noqa: E731
        _append([_line(act, on(path, *of), {**is_, **({"does": DOES[is_["stars"]]} if act == "rate" else {})},
                       stored=stored) for act, path, is_, stored, *of in said])
    work_out(files)


def _last(rows, files, paths) -> dict | None:
    """The last answer to any of these files that still counts. A line that came with an answer (a pin, say, in the same
    answer: from) stands for it. A hold never does: it's a thing of its own."""
    at, dead, line = replay(rows, files.find)[1], undone(rows), {r["id"]: r for r in rows}
    said = [r for r in rows if r["act"] in GIVEN and r["id"] not in dead and at[r["on"]["sound"], r["on"]["path"]][0] in paths
            and (r["act"] != "import" or r["is"].keys() & {"ratings", "taught", "held"})]
    last = said[-1] if said else None
    while last and last["act"] != "hold" and last.get("from"):
        last = line[last["from"][-1]]
    return last


def take_back(paths) -> tuple:
    """Undo the last answer given to any of these files, an app's or a command's, and work the ratings out: one thing you said, with
    the lines that came with it. An answer it took the place of counts again. Returns its line (None: there's none), the one that is last
    now, and why a later answer stays ("")."""
    files, rel = Files(), places.library_rel
    waits = {rel(a["path"]) for a, _why in take_in(files)["waiting"]}
    with _locked():
        rows = check()
        if not (last := _last(rows, files, paths)):
            return None, None, ""
        alive = {r["id"] for r in rows} - undone(rows)
        # (an app's correction took the earlier answer back with a line of its own)
        new = _append([_line("undo", {}, {}, undoes=i) for i in (last["id"], last["id"] + "-undo") if i in alive])
        after = _last(rows + new, files, paths)
        again = any(r["act"] == "again" and r["n"] > last["n"] and r["id"] in alive and r["on"]["path"] in paths for r in rows)
    work_out(files)
    return last, after, ("is still waiting" if waits & {rel(p) for p in paths} else "was to a sound asked again, which changes no rating" if again else "")


def unused(took, told) -> list:
    """What catch_up found that needs you, a line each."""
    rel = places.library_rel
    return ([f"waiting: {rel(a['path'])}: {why}" for a, why in took["waiting"]]
            + [f"{why}, nor which sound it was" for why in took["unread"]]
            + [f"rated, but it isn't there and no scan says which file it is now, so rate that one: {rel(p)}" for p in told["lost"]]
            + [f"the file has changed since you rated it, listen again: {rel(p)}" for p in told["changed"]]
            + [f"missing: {rel(p)}" for p in told["missing"]])


# ---- the listening apps' rows ---------------------------------------------------------------------------------
def app_rows() -> tuple:
    """The apps' own lines, in order, and those that can't be read: ([row], [(rows before it, its sound's path or "", why)]).
    The last waits while it's still being written."""
    out, bad = [], []
    for n, line in enumerate(_read(app_log_path()).split(b"\n")[:-1], 1):
        try:
            r = json.loads(line)
            if not all(isinstance(x, str) for x in (r["id"], r["t"], r["path"], r.get("undoes") or "")):
                raise TypeError
            out.append(r)
        except (ValueError, KeyError, TypeError):
            bad.append((len(out), _path_in(line), f"line {n} of the listening apps' log can't be read"))
    return out, bad


def meaning(row, kinds):
    """(act, is_) of an app's row by today's rules: a sound that's really another kind is misfiled where you heard it;
    any other rating counts in the category it was asked as, and "right" says it's filed right there. One asked again (why) stays apart.
    kinds: the log's `kinds` line."""
    asked = row.get("shown")
    if not asked:
        raise ValueError("it doesn't say which category it was asked as")
    if row["rating"] not in ("1", "2", "3", "4", "right"):
        raise ValueError(f"{row['rating']!r} isn't a rating")
    is_ = {"category": kinds["names"].get(asked, asked), **({"notes": row["note"]} if row.get("note") else {})}
    if row["rating"] == "right":
        if row.get("why") == "again":
            raise ValueError("a sound asked again is rated 1 to 4")
        return "right", is_
    is_["stars"] = int(row["rating"])
    kind, right = row.get("kind"), kinds["right"].get(asked)
    if kind:
        is_["kind"] = kind
    if row.get("why") == "again":
        return "again", is_
    if kind and right is not None and kind not in right:
        return "misfiled", is_
    return "rate", {**is_, "does": DOES[is_["stars"]]}


def _master_then(t) -> str:
    """The master's build (its `generated`), if it was there at time t."""
    with contextlib.suppress(OSError, ValueError):
        made = manifests.read(os.path.join(places.master_dir(), "manifest.json")).get("generated")
        if made and _secs(made) <= _secs(t):
            return made
    return ""


def take_in(files=None, past=None, rows=None) -> dict:
    """Add the listening apps' new rows to the log, in their order: {"taken": [(row, act)], "waiting": [(row, why)] that need you,
    "unread": [why] damaged rows that don't even say which sound}. Nothing holds up the rows behind it. A row stops waiting once
    you undo it or rate its sound again. past(row): (act, is_, more) for a row an older rule already read. rows: only
    these, not the whole of the apps' log."""
    files = files or Files()
    apps, damaged = app_rows() if rows is None else (rows, [])
    told: dict = {"taken": [], "waiting": [], "unread": [why for _k, path, why in damaged if not path]}
    waiting = [(k, {"id": "", "path": path}, why + ": rate it again") for k, path, why in damaged if path]
    taken_back = {a.get("undoes") for a in apps}
    with _locked():
        log = check()
        have = {r["id"] for r in log}
        kinds = next((r["is"] for r in reversed(log) if r["act"] == "kinds"), None)
        if not kinds:
            raise Stop(["the log has no `kinds` line to read the apps' rows by"])
        # (a row that neither rates nor takes back, the map's "not sure", says nothing to Fourier)
        if any((a.get("rating") or a.get("undoes")) and a["id"] not in have and a["id"] + "-undo" not in have for a in apps):
            _library_away()
        new: list = []
        for k, a in enumerate(apps):
            both = []                           # an undo, a rating, or a rating that takes an earlier one's place
            if a.get("undoes") in have and a["id"] + "-undo" not in have:      # (one that never came in has nothing to undo)
                both.append(_line("undo", {}, {}, id=a["id"] + "-undo", undoes=a["undoes"], heard=a["t"], row=a))
            if a.get("rating") and a["id"] not in have:
                try:
                    act, is_, more = past(a) if past else (*meaning(a, kinds), {"stored": {"ratings": {"rated_in": _master_then(a["t"])}}})
                    both.append(_line(act, files.heard(a), is_, id=a["id"], heard=a["t"], row=a, list=a.get("list"),
                                      why=a.get("why"), **more))
                except ValueError as e:
                    if a["id"] not in taken_back and a.get("why") != "again":      # (one that rates nothing needs nobody)
                        waiting.append((k, a, str(e)))
            if both:
                new += both
                have |= {r["id"] for r in both}
                told["taken"].append((a, both[-1]["act"]))
        if new:
            _append(new)
        files.save()
    # (a filing takes no star's place, nor a star a filing's)
    what = lambda a: (a["path"], a.get("rating") == "right")       # noqa: E731
    last = {what(a): k for k, a in enumerate(apps) if a.get("rating") and a["id"] in have and a.get("why") != "again"}
    told["waiting"] = [(a, why) for k, a, why in waiting if last.get(what(a), -1) < k]
    return told

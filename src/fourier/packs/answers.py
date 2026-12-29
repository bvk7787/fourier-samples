"""One record of your answers: <home>/answers/log.jsonl, which ratings.json can be worked out from.

Lines are only added, and the later line wins. An undo is a line of its own. Each has its number (n), an id, a time (t),
who wrote it (by) and a checksum (sum), and says:

  on    the sound: {"sound": sha256 of the library file, "size", "path": as the database spells it}
  act   rate {"stars", "category", "does", "notes"?, "scope"?}   misfiled {"category", "target"?, "notes"?, "scope"?}
        right {"category"}: it's filed right       pin {"verdict", "category"}       hold, release, bar, unbar, clear
        undo (undoes: a line's id)                 gone: you deleted the file
        import {slot: entry}: what a store held before the log
        kinds {"right", "names"}: how to read the listening apps' rows       list {"id", "draw"}: where a list came from

and, where it helps: heard (when you answered, if the line came later), from (lines it follows from, and goes with),
list and why (what asked you), row (the listening app's own line) and stored (the store's bookkeeping).

`does` is what the stars meant when you gave them (pin, teach or drop), so a later change of mind about that can't rewrite
an old answer. The listening apps still write <home>/annotations/log.jsonl; take_in adds their new rows here, and whatever
else writes an answer calls it first, so the later line is the later answer. The backup is a copy of the log in git:
`fourier review log --restore` puts one back. No build reads any of this yet.
"""
from __future__ import annotations

import contextlib
import fcntl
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
from ..paths import home_path, sqlite_uri
from . import manifests

ACTS = frozenset("rate misfiled right pin hold release bar unbar clear undo gone import kinds list".split())
DOES = {4: "pin", 3: "teach", 2: "teach", 1: "drop"}        # what a new answer does, unless its line says otherwise
WORD = {4: "keep", 3: "good", 2: "fine", 1: "drop"}
SECTIONS = ("ratings", "taught", "held", "colors", "auto_misfiled", "unpinned")      # today's store
JUDGED = {"ratings", "taught", "right", "barred"}           # what an answer says of a sound: these go together
MISSING_MOST = 5                    # more rated files gone than this: the library is likely away


class Stop(Exception):
    """The log can't be used as it is. names: what's wrong, one string a problem."""

    def __init__(self, names):
        self.names = list(names)
        super().__init__("; ".join(self.names))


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


def _path_in(line: bytes) -> str:
    """The sound a damaged line names, or ""."""
    m = re.search(rb'"path": ?("(?:[^"\\]|\\.)*")', line)
    try:
        return json.loads(m[1]) if m else ""
    except ValueError:
        return ""


def log_path() -> str:
    return str(home_path("answers", "log.jsonl"))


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


# The mark: how long the log was after its last write, kept outside the home, so that losing or restoring the home doesn't
# take it along.
def mark_path() -> str:
    return os.path.expanduser(f"~/.config/fourier/answers-{sha(os.path.realpath(home_path()).encode())[:8]}.json")


def _set_mark(data: bytes) -> None:
    _write(mark_path(), _dump({"bytes": len(data), "lines": data.count(b"\n"), "sha": sha(data)}).encode())


def _marked() -> dict:
    return json.loads(_read(mark_path()) or b"null") or {"bytes": 0, "lines": 0, "sha": sha(b"")}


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
    """The log's lines, or Stop: a damaged line, or lines lost since the last write."""
    data = _read(log_path())
    lost = _lost(data)
    rows, bad, _n = _scan(data if lost else data[:data.rfind(b"\n") + 1])
    if names := [f"line {n} of the answers: {why}" for n, why in bad] + ([lost] if lost else []):
        raise Stop(names)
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
        r["is"].setdefault("does", DOES[r["is"]["stars"]])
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

    The later answer wins, whichever list or category it came from. (A 3 or a 2 leaves one thing said before it: that the
    sound is misfiled in another category.) Copies with the same bytes are one sound: an answer to one replaces what was
    said of the others, and when one goes, its answers are the others'. A file that changed keeps the answers to its old
    bytes, but they count as older than any to what it holds now. So does what a store held for a copy that has gone,
    beside what it held for the file itself."""
    dead = undone(rows)
    live = [r for r in rows if r["id"] not in dead and "path" in r["on"]]
    at: dict = {}
    for r in live:
        key = r["on"]["sound"], r["on"]["path"]
        at[key] = *(at.get(key) or find(key[0], r["on"]["size"], key[1]))[:2], r["act"] == "gone"
    files: dict = defaultdict(dict)
    same: dict = defaultdict(set)
    for (sound, _path), (file, *_how) in at.items():
        same[sound].add(file)

    def order(r):
        how = at[r["on"]["sound"], r["on"]["path"]][1]
        return how in ("there", "moved"), 2 if r["act"] != "import" else how == "there", r["n"]
    for r in sorted(live, key=order):
        sound = r["on"]["sound"]
        file = at[sound, r["on"]["path"]][0]
        _apply(files[file], [files[f] for f in same[sound]], r)
    return files, at


def _apply(me, same, r) -> None:
    """One line's effect on its file's entries (me) and on those of its byte copies (same, me among them)."""
    act, is_, stored = r["act"], r["is"], r.get("stored") or {}
    cat, when = is_.get("category"), r.get("heard") or r["t"]

    def drop(section, if_=lambda e: True):
        for entries in same:
            if section in entries and if_(entries[section]):
                del entries[section]

    here = lambda e: e.get("category") == cat

    def entry(section, **said):
        # (a note stays until another replaces it, as in ratings.teach and set_ratings)
        notes = is_.get("notes") or me.get(section, {}).get("notes")
        out = {**said, "category": cat, "rated_at": when, **stored.get(section, {}), "n": r["n"], "hash": r["on"]["sound"][:16]}
        return {**out, "notes": notes} if notes else out

    def rating(**said):                         # with the bookkeeping ratings.set_ratings stores
        base = {"family": None, "out": None, "master": "manual", "source": "listen", "via": None}
        return {**base, **entry("ratings", **said), **({"scope": "set"} if is_.get("scope") == "set" else {})}

    if act == "import":
        if JUDGED & is_.keys():
            for section in JUDGED:
                me.pop(section, None)
        me.update({s: {**e, "n": r["n"], "hash": r["on"]["sound"][:16]} for s, e in is_.items()})
    elif act in ("rate", "pin"):
        does = is_["does"] if act == "rate" else "pin"
        judged = rating(verdict=is_.get("verdict") or WORD[is_["stars"]]) if does != "teach" else None
        taught = entry("taught", stars=is_["stars"]) if act == "rate" and does != "drop" else None
        # (what only teaches doesn't say it belongs in the category it was misfiled in, so that stays)
        drop("ratings", lambda e: bool(judged) or here(e) or e["verdict"] != "misfiled")
        if act == "rate":
            drop("taught")
        if taught:
            me["taught"] = taught
        if judged:
            me["ratings"] = judged
        if does == "pin":
            drop("barred")
    elif act == "misfiled":
        wrong = rating(verdict="misfiled", **({"target": is_["target"]} if is_.get("target") else {}))
        drop("ratings")
        drop("taught")
        drop("right", here)
        me["ratings"] = wrong
    elif act == "right":
        drop("ratings", lambda e: here(e) and e["verdict"] == "misfiled")
        drop("right")
        me["right"] = entry("right")
    elif act == "hold":
        me["held"] = {"since": when, **stored.get("held", {}), "n": r["n"], "hash": r["on"]["sound"][:16],
                      **({"notes": is_["notes"]} if is_.get("notes") else {})}
    elif act == "bar":
        drop("ratings", lambda e: e["verdict"] not in ("drop", "misfiled"))
        me["barred"] = {"n": r["n"], "hash": r["on"]["sound"][:16]}
    elif act in ("release", "unbar"):
        drop({"release": "held", "unbar": "barred"}[act])
    elif act == "clear":
        for section in ("ratings", "taught", "right"):
            drop(section)


# ---- which file a sound is ------------------------------------------------------------------------------------
class Files:
    """The library's files by their whole contents. Hashes are kept by path, size and time, so a file is read once."""

    def __init__(self):
        self.cache = str(home_path("cache", "answers", "hashes.json"))
        self.known: dict = json.loads(_read(self.cache) or b"{}")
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
        for (p,) in self._db.execute("SELECT path FROM samples WHERE file_hash = ? ORDER BY path", (said,)):
            if said and (got := self.hashed(p)) and got[0][:16] == said:
                return {"sound": got[0], "size": got[1], "path": p}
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


# ---- ratings.json, worked out ---------------------------------------------------------------------------------
def make(rows, files):
    """(the store, {"changed", "missing", "moved", "gone": paths}). The store has today's sections, and right and barred, which
    no build reads yet. A sound whose bytes changed keeps its answers until you rate it again, and so does one that's missing."""
    now, at = replay(rows, files.find)
    told: dict = {k: [] for k in ("changed", "missing", "moved", "gone")}
    for (sound, path), (file, how, gone) in at.items():
        if how != "there" and any(e["hash"] == sound[:16] for e in now[file].values()):
            told["gone" if how == "missing" and gone else how].append(path)
    out: dict = {"version": 1, **{k: {} for k in (*SECTIONS, "right", "barred")}}
    for file, entries in now.items():
        for k, e in entries.items():
            out[k][file] = {f: v for f, v in e.items() if f != "n"}
    return out, told


def _library_away() -> None:
    away = [(r, places.root_state(r)) for r in places.library_roots()]
    if names := [f"the library folder {r} is {s}" for r, s in away if s]:
        raise Stop(names)


def work_out(files=None, deleted=False):
    """The store worked out from the log, saved beside it as answers/ratings.json, and what to tell (make). Stop when
    the log is damaged or shorter than it was, the library is away, or more than MISSING_MOST rated files are gone, unless
    you say you deleted them."""
    files = files or Files()
    with _locked():
        rows = check()
        _library_away()
        out, told = make(rows, files)
        if deleted:
            on = {r["on"]["path"]: r["on"] for r in rows if "path" in r["on"]}
            _append([_line("gone", on[p], {}) for p in told["missing"]])
        elif len(told["missing"]) > MISSING_MOST:
            raise Stop([f"{len(told['missing'])} rated files are missing"] + [f"missing: {p}" for p in told["missing"]])
        _write(str(home_path("answers", "ratings.json")), json.dumps(out, indent=1, sort_keys=True).encode())
        files.save()
    return out, told


# ---- the listening apps' rows ---------------------------------------------------------------------------------
def app_rows() -> tuple:
    """The apps' own lines, in order, and those that can't be read: ([row], [(rows before it, its sound's path or "", why)]).
    The last waits while it's still being written."""
    out, bad = [], []
    for n, line in enumerate(_read(app_log_path()).split(b"\n")[:-1], 1):
        try:
            r = json.loads(line)
            out.append((r["id"], r["t"], r["path"]) and r)
        except (ValueError, KeyError, TypeError):
            bad.append((len(out), _path_in(line), f"line {n} of the listening apps' log can't be read"))
    return out, bad


def meaning(row, kinds):
    """(act, is_) of an app's row by today's rules: a sound that's really another kind is misfiled where you heard it;
    any other rating counts in the category it was asked as. kinds: the log's `kinds` line."""
    asked = row.get("shown")
    if not asked:
        raise ValueError("it doesn't say which category it was asked as")
    if row["rating"] not in ("1", "2", "3", "4"):
        raise ValueError(f"{row['rating']!r} isn't a rating")
    is_ = {"category": kinds["names"].get(asked, asked), "stars": int(row["rating"])}
    if row.get("note"):
        is_["notes"] = row["note"]
    kind, right = row.get("kind"), kinds["right"].get(asked)
    if kind:
        is_["kind"] = kind
        if right is not None and kind not in right:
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
        if any(a["id"] not in have and a["id"] + "-undo" not in have for a in apps):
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
                    if a["id"] not in taken_back:
                        waiting.append((k, a, str(e)))
            if both:
                new += both
                have |= {r["id"] for r in both}
                told["taken"].append((a, both[-1]["act"]))
        if new:
            _append(new)
        files.save()
    last = {a["path"]: k for k, a in enumerate(apps) if a.get("rating") and a["id"] in have}
    told["waiting"] = [(a, why) for k, a, why in waiting if last.get(a["path"], -1) < k]
    return told


# ---- beside today's store --------------------------------------------------------------------------------------
def compare(today, rows, files) -> dict:
    """The store worked out from these lines beside today's, every field of every entry but the hash (today's covers a file's
    first 8 KB): {"unused": [(section, path)] sounds answered since the starting copy; "differ": [(section, path, fields)]}."""
    now = make(rows, files)[0]
    start = max((i for i, r in enumerate(rows) if r["by"] == "migration"), default=-1) + 1
    names = {r["id"]: r["on"].get("path") for r in rows}
    since = {names[r.get("undoes") or r["id"]] for r in rows[start:]}
    told: dict = {"unused": [], "differ": []}
    for k in SECTIONS:
        t, n = today.get(k) or {}, now[k]
        for p in sorted({*t, *n}):
            a, b = ({f: v for f, v in (s.get(p) or {}).items() if f != "hash"} for s in (t, n))
            if a != b and p in since:
                told["unused"].append((k, p))
            elif a != b:
                told["differ"].append((k, p, {f: (a.get(f), b.get(f)) for f in {*a, *b} if a.get(f) != b.get(f)}))
    return told

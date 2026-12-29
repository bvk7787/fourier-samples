"""One record of your answers: <home>/answers/log.jsonl, which ratings.json can be worked out from.

Lines are only added, never changed; an undo is a line of its own. Each has its number (n), an id, when it was
written (t), who wrote it (by) and a checksum (sum), and says:

  on    what it's about: a sound {"sound": sha256 of the library file, "size", "path": as the database spells it},
        or a scene or kit {"set", "version", "item", "heard": its fingerprint}
  act   rate {"stars", "category", "does", "notes"?, "scope"?}   misfiled {"category", "target"?, "notes"?, "scope"?}
        right {"category"}: it's filed right       pin {"verdict", "category"}       hold, release, bar, unbar, clear
        undo (undoes: a line's id)                 same {"sound", "size"}: new bytes, the same sound
        import {slot: entry}: what a store held before the log
        annoy {"says"}, fixed {"note": id}         kinds {"right", "names", "past"?}, list {"id", "draw"}: how to read an app's rows
        skip {"raw"}, lost {"had"}, gone: a damaged line, lost lines or a missing file someone has looked at

and, where it helps: heard (when you heard it, if that isn't when the line was written), before (the line it goes in
front of), from (lines it follows from, and goes with), list and why (what asked you), played (the file you heard),
row (the listening app's own line) and stored (the store's bookkeeping: rated_at, source, rated_in, ...).

The order of the lines decides. A time is only information, since a clock can be wrong: a late answer to a sound that has
others is placed by you. `does` is what the stars meant when you gave them (pin, teach or drop),
so a later change of mind about that can't rewrite an old answer.

The listening apps still write <home>/annotations/log.jsonl; take_in adds their new rows here. After each write the
log's length and checksum are saved outside the home (mark_path), so lines lost from its end are noticed. No build
reads any of this yet: `fourier review log` compares it with ratings.json.
"""
from __future__ import annotations

import contextlib
import fcntl
import glob
import hashlib
import json
import os
import sqlite3
import time
import unicodedata
import uuid
from collections import defaultdict
from datetime import datetime

from .. import places
from ..paths import home_path, sqlite_uri
from . import manifests

ACTS = frozenset("rate misfiled right pin hold release bar unbar clear undo same import annoy fixed kinds list "
                 "skip lost gone".split())
DOES = {4: "pin", 3: "teach", 2: "teach", 1: "drop"}        # what a new answer does, unless its line says otherwise
WORD = {4: "keep", 3: "good", 2: "fine", 1: "drop"}
SECTIONS = ("ratings", "taught", "held", "colors", "auto_misfiled", "unpinned")      # today's store
JUDGED = ("score", "wrong", "taught", "right", "barred")    # what an answer says of a sound: these go together
MISSING_MOST = 5                    # more rated files gone than this: the library is likely away


class Stop(Exception):
    """The log can't be used as it is. names: what's wrong, one string a problem."""

    def __init__(self, names):
        self.names = list(names)
        more = f"; and {len(self.names) - 5} more" if len(self.names) > 5 else ""
        super().__init__("; ".join(self.names[:5]) + more)


class Unsure(Exception):
    """A late answer to a sound you've answered before: only you can say which came first."""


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


def _write(path, doc) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path + ".tmp", "w", encoding="utf-8") as f:
        json.dump(doc, f, indent=1, sort_keys=True)
        f.flush()
        os.fsync(f.fileno())
    os.replace(path + ".tmp", path)


def log_path() -> str:
    return str(home_path("answers", "log.jsonl"))


def app_log_path() -> str:
    return str(home_path("annotations", "log.jsonl"))


# ---- the log -------------------------------------------------------------------------------------------------
def scan(path=None):
    """(rows, problems [(line, why)], the next line's number). A damaged line is named, never raised."""
    return _scan(_read(path or log_path()))


def _read(path) -> bytes:
    try:
        with open(path, "rb") as f:
            return f.read()
    except FileNotFoundError:
        return b""


def _scan(data: bytes):
    lines = data.split(b"\n")
    tail = lines.pop()
    whole = len(lines)
    if tail:
        lines.append(tail)
    rows: list = []
    bad: dict = {}
    ids: set = set()
    shift = 0
    for n, line in enumerate(lines, 1):
        why, r = None, {}
        try:
            r = json.loads(line)
            if r["sum"] != _checksum(r):
                why = "its checksum is wrong"
            elif r["act"] not in ACTS:
                why = f"a kind this version doesn't know ({r['act']})"
            elif r["id"] in ids:
                why = "it's there twice"
            elif {r.get("undoes"), r.get("before"), *r.get("from", ())} - {None} - ids:
                why = "it points at a line that isn't there"
        except (ValueError, KeyError, TypeError, AttributeError):
            why = "it can't be read"
        if n > whole:
            why = "it was cut short"
        if why:
            bad[n] = why
            continue
        if r["n"] - n != shift:
            bad[n], shift = f"it's numbered {r['n']}: lines before it are missing or extra", r["n"] - n
        ids.add(r["id"])
        rows.append(r)
    seen = {r["is"]["raw"] for r in rows if r["act"] == "skip"}
    bad = {n: why for n, why in bad.items() if _raw(lines[n - 1]) not in seen}
    return rows, sorted(bad.items()), len(lines) + shift + 1


def _raw(line: bytes) -> str:
    return sha(line)[:12]


_HELD: set = set()


@contextlib.contextmanager
def _locked():
    """Hold the log against other writers. The lock is a file of its own, because a restore replaces the log."""
    path = log_path() + ".lock"
    if path in _HELD:
        yield
        return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "a") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        _HELD.add(path)
        try:
            yield
        finally:
            _HELD.discard(path)


# The mark: how long the log was after its last write. It's kept outside the home, one file a home, so that losing or
# restoring the home doesn't take it along.
def mark_path() -> str:
    return os.path.expanduser(f"~/.config/fourier/answers-{sha(os.path.realpath(home_path()).encode())[:8]}.json")


def _mark() -> dict:
    try:
        with open(mark_path(), encoding="utf-8") as f:
            return json.load(f)
    except (FileNotFoundError, ValueError):     # (it's a second look at the log: without it no answer is lost)
        return {}


def _set_mark(data: bytes, rows) -> None:
    _write(mark_path(), {"home": str(home_path()), "bytes": len(data), "lines": data.count(b"\n"), "sha": sha(data),
                         "last": rows[-1]["id"] if rows else None})


def _lost(data: bytes) -> str | None:
    """What the mark says is gone from the log, or None."""
    m = _mark()
    if not m or sha(data[:m["bytes"]]) == m["sha"]:
        return None
    n = data.count(b"\n")
    return f"the log isn't the one last written: it had {m['lines']:,} lines and has {n:,}. Restore it from a backup"


def _append(new) -> list:
    """Write these lines (without n and sum) at the end and move the mark. Call it holding the lock."""
    path = log_path()
    data = _read(path)
    lost = _lost(data)
    rows, _bad, n = _scan(data)
    start = b""
    whole = data.rfind(b"\n") + 1
    if data[whole:]:                            # a crash cut the last line short
        start = b"\n"
        if _unconfirmed(data):
            new = [_line("skip", {}, {"raw": _raw(data[whole:])}, by="fourier"), *new]
    out = [{**r, "n": n + i} for i, r in enumerate(new)]
    text = start + b"".join(_text(r) for r in out)
    with open(path, "ab") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    if not lost:                                # (once lines are lost, the mark stays until someone has looked)
        _set_mark(data + text, out or rows)
    return out


def _text(r) -> bytes:
    return (_dump({**r, "sum": _checksum(r)}) + "\n").encode()


def _unconfirmed(data: bytes) -> bool:
    """Whether the log ends in part of a line that was never confirmed as saved: nothing anyone needs to look at."""
    whole = data.rfind(b"\n") + 1
    return bool(data[whole:]) and not _lost(data) and whole >= _mark().get("bytes", 0)


def _line(act, on, is_, by="you", now=None, id=None, **more) -> dict:
    if act not in ACTS:
        raise ValueError(act)
    return {"v": 2, "id": id or f"{time.time_ns()}-{uuid.uuid4().hex[:6]}", "t": now or _now(), "by": by, "act": act,
            "on": on or {}, "is": dict(is_ or {}), **{k: v for k, v in more.items() if v is not None}}


def add(act, on=None, is_=None, *, heard=None, **more) -> dict:
    """Add one line and return it. on: Files.subject(path) for a sound. heard: you answered then, not now. If the
    sound has other answers, say where it goes (before: a line's id, or "" for the newest), or Unsure is raised. Damage elsewhere never stops an answer from being saved."""
    r = _line(act, on, is_, **more)
    if act == "rate" and "set" not in r["on"]:
        r["is"].setdefault("does", DOES[r["is"]["stars"]])
    with _locked():
        rows, _bad, _n = scan()
        if gone := {r.get("undoes"), r.get("before")} - {None} - {x["id"] for x in rows}:
            raise ValueError(f"no line {', '.join(map(str, gone))}")
        if heard:
            r["heard"] = heard
            if "before" not in r and (at := place(rows, r)):
                r["before"] = at
        return _append([r])[-1]


# ---- late answers --------------------------------------------------------------------------------------------
def place(rows, new, earlier=frozenset(), later=frozenset()):
    """The id of the line a late answer goes in front of, or None for the end. earlier, later: the lines known to come
    before and after it. Unsure when another answer to the sound could be either."""
    about = [r for r in order(rows) if r["on"].get("sound") == new["on"].get("sound")]
    low = max((i + 1 for i, r in enumerate(about) if r["id"] in earlier), default=0)
    high = next((i for i in range(low, len(about)) if about[i]["id"] in later), len(about))
    if low < high:
        r = about[low]
        raise Unsure(f"was it before or after line {r['n']} ({r['act']}, {r.get('heard') or r['t']})?")
    return about[high]["id"] if high < len(about) else None


def order(rows) -> list:
    """The lines as they count: file order, with each late one right in front of the line it names."""
    ids, front, out = {r["id"] for r in rows}, defaultdict(list), []
    late = lambda r: r.get("before") in ids
    for r in rows:
        if late(r):
            front[r["before"]].append(r)
    for r in rows:
        todo = [] if late(r) else [r]
        while todo:                             # (a late line can have late ones in front of it)
            if first := front.pop(todo[-1]["id"], None):
                todo += reversed(first)
            else:
                out.append(todo.pop())
    return out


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


def replay(rows) -> dict:
    """What the log says: {"sounds": {(sound, path): {slot: entry}}, "sizes", "items", "notes", "gone", "undone"}.

    Each answer counts for its own question, and the later one wins: how good a sound is (score, taught), where it
    belongs (wrong, right), hold, bar. A pin says it belongs in its category, so it ends "wrong" there and a bar.
    Copies with the same bytes are one sound: an answer to one replaces what was said of the others."""
    dead = undone(rows)
    live = [r for r in order(rows) if r["id"] not in dead]
    new_bytes = {r["on"]["sound"]: r["is"] for r in live if r["act"] == "same"}
    S: dict = {}
    copies = defaultdict(list)
    sizes: dict = {}
    items, notes, gone = {}, {}, set()
    for n, r in enumerate(live):
        act, on, is_ = r["act"], r["on"], r["is"]
        if act == "annoy":
            notes[r["id"]] = {**is_, "on": on, "t": r["t"]}
        elif act == "fixed":
            notes.pop(is_["note"], None)
        elif "set" in on:                       # by its fingerprint, so a version that sounds the same keeps the rating
            items[on["set"], on.get("heard") or (on["version"], on["item"])] = {**on, **is_}
        if "path" not in on or act in ("annoy", "same"):
            continue
        sound, size, seen = on.get("sound") or "path:" + on["path"], on.get("size"), set()
        while sound in new_bytes and sound not in seen:
            seen.add(sound)
            sound, size = new_bytes[sound]["sound"], new_bytes[sound].get("size")
        key = (sound, on["path"])
        sizes.setdefault(sound, size)
        if key not in S:
            S[key] = {}
            copies[sound].append(key)
        if act == "gone":
            gone.add(key)
            continue
        gone.discard(key)
        _apply(S[key], [S[k] for k in copies[sound]], r, n)
    return {"sounds": {k: v for k, v in S.items() if v}, "sizes": sizes, "items": items, "notes": notes, "gone": gone,
            "undone": dead}


def _apply(me, same, r, n) -> None:
    """One line's effect on its sound's slots (me) and on those of its byte copies (same, me among them)."""
    act, is_ = r["act"], r["is"]
    cat, stored = is_.get("category"), r.get("stored") or {}

    def drop(slot, when=lambda e: True):
        for slots in same:
            if slot in slots and when(slots[slot]):
                del slots[slot]

    here = lambda e: e.get("category") == cat
    # (a note stays until another replaces it, as in ratings.teach and set_ratings)
    old = next((me[s]["notes"] for s in ("score", "wrong") if me.get(s, {}).get("notes")), None)
    old_taught = me.get("taught", {}).get("notes")

    def entry(kind, notes, **said):
        out = {**said, "category": cat, "rated_at": r.get("heard") or r["t"], **stored.get(kind, {}), "n": n, "line": r["id"]}
        if is_.get("notes") or notes:
            out["notes"] = is_.get("notes") or notes
        return out

    def rating(**said):                         # with the bookkeeping ratings.set_ratings stores
        base = {"family": None, "out": None, "master": "manual", "source": "listen", "via": None}
        return {**base, **entry("ratings", old, **said), **({"scope": "set"} if is_.get("scope") == "set" else {})}

    if act == "import":
        me.update({s: {**e, "n": n, "line": r["id"]} for s, e in is_.items()})
    elif act in ("rate", "pin"):
        does = is_["does"] if act == "rate" else "pin"
        score = rating(verdict=is_.get("verdict") or WORD[is_["stars"]]) if does != "teach" else None
        drop("score")
        if act == "rate":
            drop("taught")
            if does != "drop":
                me["taught"] = entry("taught", old_taught, stars=is_["stars"])
        if score:
            me["score"] = score
        if does == "pin":
            drop("wrong", here)
            drop("barred")
    elif act == "misfiled":
        wrong = rating(verdict="misfiled")
        if is_.get("target"):
            wrong["target"] = is_["target"]
        drop("score", lambda e: here(e) and e["verdict"] != "drop")
        drop("right", here)
        drop("wrong")
        me["wrong"] = wrong
    elif act == "right":
        drop("wrong", here)
        drop("right")
        me["right"] = entry("right", None)
    elif act == "hold":
        me["held"] = {"since": r.get("heard") or r["t"], **stored.get("held", {}), "n": n, "line": r["id"],
                      **({"notes": is_["notes"]} if is_.get("notes") else {})}
    elif act == "release":
        drop("held")
    elif act == "bar":
        drop("score", lambda e: e["verdict"] != "drop")
        me["barred"] = {"n": n, "line": r["id"]}
    elif act == "unbar":
        drop("barred")
    elif act == "clear":
        for slot in ("score", "taught", "wrong", "right"):
            drop(slot)


# ---- which file a sound is ------------------------------------------------------------------------------------
class Files:
    """The library's files by their whole contents. Hashes are kept by path, size and time (cache), so a file is read
    once. The database says how a path is spelled and which files have a size."""

    def __init__(self, cache=None):
        self.cache = cache or str(home_path("cache", "answers", "hashes.json"))
        self.known: dict = {}
        self._new, self._db, self._shown = False, None, None
        with contextlib.suppress(FileNotFoundError, ValueError), open(self.cache, encoding="utf-8") as f:
            self.known = json.load(f)

    def _rows(self, sql, args) -> list:
        if self._db is None:
            db = home_path("library.db")
            if not db.exists():
                raise Stop([f"there's no library database at {db}: `fourier tools scan` makes it"])
            self._db = sqlite3.connect(sqlite_uri(db, mode="ro"), uri=True)
        return self._db.execute(sql, args).fetchall()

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
            self._new = True
        return k[2], k[0]

    def save(self) -> None:
        if self._new:
            _write(self.cache, self.known)
            self._new = False

    def library_path(self, path) -> str:
        """The library file a path means, spelled as in the database: a whole path, one from inside the library, or a
        master file's (its source). ValueError for any other file, such as a render."""
        forms = sorted({path, unicodedata.normalize("NFC", path), unicodedata.normalize("NFD", path)})
        q = ",".join("?" * len(forms))
        got = self._rows(f"SELECT path FROM samples WHERE path IN ({q}) OR rel_path IN ({q})", (*forms, *forms))
        got = [(path,)] if (path,) in got else got
        if len(got) > 1:
            raise ValueError(f"{len(got)} library files are called {path}")
        if got:
            return got[0][0]
        if src := self._sources().get(os.path.realpath(path)):
            return src
        raise ValueError(f"{path} isn't a scanned file of the library")

    def _master(self) -> dict:
        if self._shown is None:
            m = places.master_dir()
            try:
                self._shown = (m, manifests.read(os.path.join(m, "manifest.json")))
            except (OSError, ValueError):
                self._shown = (m, {})
        return self._shown[1]

    def _sources(self) -> dict:
        cats = self._master().get("categories") or {}
        root = os.path.realpath(self._shown[0]) if self._shown else ""
        return {os.path.join(root, c, e["out"]): e["src"] for c, d in cats.items() for e in d.get("entries") or ()}

    def subject(self, path) -> dict:
        """What a line about the sound at this path says it's on."""
        path = self.library_path(path)
        got = self.hashed(path)
        if not got:
            raise ValueError(f"{path} isn't on the disk")
        return {"sound": got[0], "size": got[1], "path": path}

    def master_then(self, t) -> str | None:
        """The master's build (its `generated`), if it was there at time t."""
        made = self._master().get("generated")
        return made if made and _secs(made) <= _secs(t) else None

    def played(self, row, on) -> dict | None:
        """What you heard for an app's row: its own name for the file, and the file's sha256 where that's certain."""
        name = row.get("file")
        if not name:
            return None
        if name == "library original":
            return {"as": name, "sound": on["sound"]}
        if name.endswith(" curated") and self.master_then(row["t"]):
            out = next((m for m, src in self._sources().items() if src == on["path"]), None)
            if out and (got := self.hashed(out)):
                return {"as": name, "sound": got[0]}
        return {"as": name}

    def find(self, sound, size, path):
        """(path, how) of a sound now. how: there; moved, to a file with its bytes (the same name first); changed: other
        bytes are at its path; missing."""
        at = self.hashed(path)
        if sound.startswith("path:"):
            return path, "there" if at else "missing"
        if at and at[0] == sound:
            return path, "there"
        name = os.path.basename(path).lower()
        same = [p for (p,) in self._rows("SELECT path FROM samples WHERE file_size_bytes = ?", (size,))]
        for p in sorted(same, key=lambda p: (os.path.basename(p).lower() != name, p)):
            if (self.hashed(p) or ("",))[0] == sound:
                return p, "moved"
        return path, "changed" if at else "missing"


# ---- ratings.json, worked out ---------------------------------------------------------------------------------
def make(rows, files):
    """(the store, what to tell: {"changed", "missing", "moved", "disagree", "gone"} lists of paths). The store has
    today's sections, and right, barred, items and annoyances, which no build reads yet.

    A sound whose bytes changed keeps its answers (listen again), and so does one that's missing. Where two sounds'
    answers reach one file, the file's own win over those of a copy that's gone, and the later of two alike."""
    st = replay(rows)
    told: dict = {k: [] for k in ("changed", "missing", "moved", "disagree", "gone")}
    claims = defaultdict(list)
    first: dict = {}
    judged = lambda slots: {s: tuple(slots[s].get(f) for f in ("verdict", "stars", "category", "target"))
                            for s in ("score", "wrong", "taught") if s in slots}
    for (sound, path), slots in st["sounds"].items():
        at, how = files.find(sound, st["sizes"].get(sound), path)
        if how != "there":
            told["gone" if how == "missing" and (sound, path) in st["gone"] else how].append(path)
        if judged(slots) and judged(first.setdefault(sound, slots)) != judged(slots):
            told["disagree"].append(path)
        rank = {"there": 0, "moved": 1}.get(how, 2)
        claims[at].append((rank, -max(e["n"] for e in slots.values()), sound, slots))
    out: dict = {"version": 1, **{k: {} for k in (*SECTIONS, "right", "barred")}}
    for at, all_ in claims.items():
        all_.sort(key=lambda c: c[:3])
        said: dict = {}
        for _rank, _n, sound, slots in all_:
            if set(JUDGED) & set(said):
                slots = {s: e for s, e in slots.items() if s not in JUDGED}
            for s, e in slots.items():
                said.setdefault(s, (sound, e))
        # (the store has room for one verdict a sound: how good it is, then where it belongs)
        if "score" in said or "wrong" in said:
            said["ratings"] = said.get("score") or said["wrong"]
        for k in (*SECTIONS, "right", "barred"):
            if k in said:
                sound, e = said[k]
                out[k][at] = {**{f: v for f, v in e.items() if f not in ("n", "line")},
                              **({} if sound.startswith("path:") else {"hash": sound[:16]})}
    out["items"], out["annoyances"] = list(st["items"].values()), st["notes"]
    return out, told


def check() -> list:
    """The log's lines, or Stop: a damaged line, or lines lost since the last write."""
    data = _read(log_path())
    if _unconfirmed(data):
        with _locked():
            _append([])
        data = _read(log_path())
    rows, bad, _n = _scan(data)
    names = [f"line {n} of the answers: {why}" for n, why in bad]
    if lost := _lost(data):
        names.append(lost)
    if names:
        raise Stop(names)
    return rows


def _library_away() -> None:
    away = [(r, places.root_state(r)) for r in places.library_roots()]
    if names := [f"the library folder {r} is {s}" for r, s in away if s]:
        raise Stop(names)


def work_out(files=None):
    """The store worked out from the log, saved beside it as answers/ratings.json, and what to tell (make). Stop when
    the log is damaged or shorter than it was, the library is away, or more than MISSING_MOST rated files are gone."""
    files = files or Files()
    with _locked():
        rows = check()
        _library_away()
        out, told = make(rows, files)
        if len(told["missing"]) > MISSING_MOST:
            raise Stop([f"{len(told['missing'])} rated files are missing"] + [f"missing: {p}" for p in told["missing"]])
        _write(str(home_path("answers", "ratings.json")), out)
        files.save()
    return out, told


# ---- the listening apps' rows ---------------------------------------------------------------------------------
def app_rows() -> list:
    """The apps' own lines, in order. Stop on one that can't be read (the last, still being written, waits)."""
    out, bad = [], []
    data = _read(app_log_path())
    for n, line in enumerate(data[:data.rfind(b"\n") + 1].splitlines(), 1):
        if not line.strip():
            continue
        try:
            r = json.loads(line)
            out.append((r["id"], r["t"], r["path"]) and r)
        except (ValueError, KeyError, TypeError):
            bad.append(f"line {n} of {app_log_path()} can't be read")
    if bad:
        raise Stop(bad)
    return out


def meaning(row, kinds):
    """(act, is_) of an app's row by today's rules: a sound that's really another kind is misfiled where you heard it;
    any other rating counts in the category it was asked as. kinds: the log's `kinds` line."""
    asked = row.get("shown")
    if not asked:
        raise ValueError("it doesn't say which category it was asked as")
    is_ = {"category": kinds["names"].get(asked, asked), "stars": int(row["rating"])}
    if row.get("note"):
        is_["notes"] = row["note"]
    kind, right = row.get("kind"), kinds["right"].get(asked)
    if kind:
        is_["kind"] = kind
        if right is not None and kind not in right:
            return "misfiled", is_
    return "rate", {**is_, "does": DOES[is_["stars"]]}


def take_in(files=None, past=None, rows=None, settle=None) -> dict:
    """Add the listening apps' new rows to the log, in their order: {"taken": [(row, act)], "waiting": [(row, why)],
    "differ": [row ids whose line has changed since it was taken]}. A row waits when its sound isn't in the library, or
    you answered it elsewhere too and only you can say which came first (settle: {row id: "newest" or "oldest"}).
    past(row): (act, is_, more) for a row an older rule already read. rows: only these, not the whole of the apps' log."""
    files, settle = files or Files(), settle or {}
    told: dict = {"taken": [], "waiting": [], "differ": []}
    apps = app_rows() if rows is None else rows
    with _locked():
        rows = check()
        have = {r["id"]: r for r in rows}
        kinds = next((r["is"] for r in reversed(rows) if r["act"] == "kinds"), None)
        new: list = []
        known: dict = {}
        for i, a in enumerate(apps):
            known[a["id"]] = known[a["id"] + "-undo"] = i
            old = have.get(a["id"]) or have.get(a["id"] + "-undo")
            if old and old.get("row") != a:
                told["differ"].append(a["id"])
        if any(a["id"] not in have and a["id"] + "-undo" not in have for a in apps):
            _library_away()
        for i, a in enumerate(apps):
            both = []                           # an undo, a rating, or a rating that takes an earlier one's place
            try:
                if a.get("undoes") and a["id"] + "-undo" not in have:
                    if a["undoes"] not in have:
                        raise ValueError("the answer it undoes isn't in the log yet")
                    both.append(_line("undo", {}, {}, id=a["id"] + "-undo", undoes=a["undoes"], heard=a["t"], row=a))
                if a.get("rating") and a["id"] not in have:
                    act, is_, more = past(a) if past else (*_read_row(a, i, kinds), {})
                    on = files.subject(a["path"])
                    r = _line(act, on, is_, id=a["id"], heard=a["t"], row=a, list=a.get("list"), why=a.get("why"),
                              played=files.played(a, on), **more)
                    if "stored" not in r:
                        r["stored"] = {"ratings": {"rated_in": files.master_then(a["t"]) or ""}}
                    r["before"] = _settled([*rows, *new, *both], r, i, known, settle.get(a["id"]))
                    both.append({k: v for k, v in r.items() if v is not None})
            except (ValueError, Unsure) as e:
                told["waiting"].append((a, str(e)))
                continue
            for r in both:
                have[r["id"]] = r
                new.append({**r, "n": 0})
            if both:
                told["taken"].append((a, both[-1]["act"]))
        if new:
            _append([{k: v for k, v in r.items() if k != "n"} for r in new])
        files.save()
    return told


def _read_row(a, i, kinds):
    if kinds is None:
        raise ValueError("the log has no `kinds` line to read it by")
    if i < kinds.get("past", 0):                # (it was read by an older rule)
        raise ValueError("it's from before the log, which has lost it: restore the log from a backup")
    return meaning(a, kinds)


def _settled(rows, r, i, known, said):
    """Where an app's row goes: after the starting copy and the rows above it in the app's log, before those below it."""
    if said:
        about = [x["id"] for x in order(rows) if x["on"].get("sound") == r["on"]["sound"]]
        return about[0] if said == "oldest" and about else None
    before = {k for k, j in known.items() if j < i}
    return place(rows, r, earlier=before | {x["id"] for x in rows if x["by"] == "migration"}, later=known.keys() - before)


# ---- damage and loss ------------------------------------------------------------------------------------------
def restore(copy) -> int:
    """Bring lost and damaged lines back from a copy of the log: the copy's lines, then those only the log has, damaged
    ones too, so whatever the copy doesn't mend is still named. The log as it was stays beside it, dated. Returns how
    many lines came back."""
    path = log_path()
    kept = _read(copy)
    theirs, bad, n = _scan(kept)
    if bad or not theirs:
        raise Stop([f"line {k} of {copy}: {why}" for k, why in bad] or [f"{copy} holds no answers"])
    with _locked():
        data = _read(path)
        mine = {r["id"]: r for r in _scan(data)[0]}
        ids = {r["id"] for r in theirs}
        text, at = kept, 0                      # at: the last whole line's number
        for line in data.splitlines():
            r = _row(line)
            at = r["n"] if r else at + 1
            if r and r["id"] in mine and r["id"] not in ids:
                n = max(n, r["n"])              # (a gap in the numbers stays a gap, so it's still named)
                text += _text({**{k: v for k, v in r.items() if k != "sum"}, "n": n})
                n += 1
            elif not r and at >= n:
                text += line + b"\n"
                n += 1
        if data:
            os.replace(path, path + time.strftime(".before-restore-%Y%m%d-%H%M%S"))
        with open(path + ".tmp", "wb") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(path + ".tmp", path)
        rows = _scan(text)[0]
        if not _mark() or _mark()["last"] in {r["id"] for r in rows}:
            _set_mark(text, rows)
        return len(ids - mine.keys())


def _row(line: bytes):
    """The line as a dict when it's whole, else None."""
    try:
        r = json.loads(line)
        return r if r["sum"] == _checksum(r) else None
    except (ValueError, KeyError, TypeError, AttributeError):
        return None


def accept(files=None) -> list:
    """You've looked at what's wrong, and the log goes on without it: each damaged line, the lines lost from the end and
    each missing file gets a line that says so. Returns what was accepted, as Stop names it."""
    files = files or Files()
    with _locked():
        data = _read(log_path())
        rows, bad, _n = _scan(data)
        lines = data.split(b"\n")
        names = [f"line {n}: {why}" for n, why in bad]
        new = [_line("skip", {}, {"raw": _raw(lines[n - 1])}) for n, _why in bad]
        lost = _lost(data)
        if lost:
            names.append(lost)
            new.append(_line("lost", {}, {"had": _mark()["lines"]}))
        _library_away()
        missing = set(make(rows, files)[1]["missing"])
        for r in {r["on"]["path"]: r for r in rows if r["on"].get("path") in missing}.values():
            names.append(f"missing: {r['on']['path']}")
            new.append(_line("gone", r["on"], {}))
        if new:
            _append(new)
            data = _read(log_path())
            _set_mark(data, _scan(data)[0])
        return names


# ---- beside today's store --------------------------------------------------------------------------------------
def compare(today, rows, files) -> dict:
    """The store worked out from these lines beside today's, every field of every entry:
    {"unused": [(section, path)] an answer newer than the starting copy, which today's store hasn't got;
     "differ": [(section, path, {field: (today's, the log's)})] anything else;
     "short": how many entries differ only in how much of the file their hash covers}."""
    end = max((i for i, r in enumerate(rows) if r["by"] == "migration"), default=-1) + 1
    now = make(rows, files)[0]
    then = make(rows[:end], files)[0] if end < len(rows) else now
    told: dict = {"unused": [], "differ": [], "short": 0}
    for k in SECTIONS:
        t, n, b = today.get(k) or {}, now[k], then[k]
        for p in sorted({*t, *n}):
            diff, short = _fields(t.get(p), n.get(p), p)
            told["short"] += short
            if not diff:
                continue
            new = n.get(p) != b.get(p) and not _fields(t.get(p), b.get(p), p)[0]
            if new:
                told["unused"].append((k, p))
            else:
                told["differ"].append((k, p, diff))
    return told


def _fields(a, b, path):
    """({field: (a's, b's)}, whether the hashes differ only because a's covers the file's first 8 KB)."""
    if a is None or b is None:
        return ({} if a is b else {"entry": (a, b)}), False
    diff = {f: (a.get(f), b.get(f)) for f in {*a, *b} if a.get(f) != b.get(f) or (f in a) != (f in b)}
    if a.get("hash") and "hash" in diff and a["hash"] == _first_8k(path):
        return {f: v for f, v in diff.items() if f != "hash"}, True
    return diff, False


def _first_8k(path) -> str | None:
    from ..ingest.importer import QUICK_BYTES
    try:
        with open(path, "rb") as f:
            return sha(f.read(QUICK_BYTES))[:16]
    except OSError:
        return None


# ---- the lists the map asks from ------------------------------------------------------------------------------
def review_lists(rows) -> list:
    """The map's review lists, oldest first: {"id", "title", "blind", "withdrawn", "sounds": how many, "answered",
    "draw"}. draw: what its sounds were drawn from at random (a `list` line), or None. An answer belongs to the list
    that asked, and a sound can have one in each."""
    dead = undone(rows)
    draw = {r["is"]["id"]: r["is"].get("draw") for r in rows if r["act"] == "list"}
    said = defaultdict(set)
    for r in rows:
        if r.get("list") and r["id"] not in dead:
            said[r["list"]].add(r["on"].get("path"))
    out = []
    for f in glob.glob(str(home_path("annotations", "review", "*.json"))):
        with open(f, encoding="utf-8") as g:
            d = json.load(g)
        out.append({"id": d["id"], "title": d["title"], "blind": d["blind"], "added": d["added"], "sounds": len(d["sounds"]),
                    "withdrawn": os.path.exists(f[:-5] + ".withdrawn"), "answered": len(said[d["id"]]), "draw": draw.get(d["id"])})
    return sorted(out, key=lambda d: (d["added"], d["id"]))


def random_answers(rows) -> list:
    """The standing answers to sounds drawn at random, which say how good a category is: an app's `random` questions, and
    lists known to be a random draw."""
    dead = undone(rows)
    drawn = {r["is"]["id"] for r in rows if r["act"] == "list" and r["is"].get("draw")}
    return [r for r in rows if r["act"] in ("rate", "misfiled") and r["id"] not in dead
            and (r.get("why") == "random" or r.get("list") in drawn)]

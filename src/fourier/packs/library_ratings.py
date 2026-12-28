"""Rating a sound the master doesn't hold: `fourier review rate` and `import` look here when
the master's files don't match a query.

A target is a dict like `ratings.rateable`'s, with no `out` (it has no place yet), its home
from the last build as `category` (None: no build gave it one) and `library`: True. The sample
has to be scanned: its rating is stored by path, and every build reads it from there.
"""
from __future__ import annotations

import os
import re
from typing import Any

from sqlalchemy import select

from ..db.models import Sample
from ..places import library_rel
from .curate_config import MIRROR_ROOT_RE

LIMIT = 200                 # matches kept for one query: a name with more isn't one sound
_COLS = select(Sample.id, Sample.path, Sample.rel_path, Sample.duration_s, Sample.sample_rate,
               Sample.file_hash)


class Library:
    """The analyzed library as `review rate` and `import` search it, for one command: the
    database and the last build's routes are read once. Used in a `with`."""

    def __init__(self, master_dir, targets=None):
        self.master_dir, self._targets, self._held = master_dir, targets, None
        self._filled: set = set()               # the categories the master holds files in
        self._rated: set = set()                # the sources with a stored rating
        self.exact = False                      # the last find's query was a whole path
        self._routes: tuple | None = None
        self._scope: Any = None
        self.session: Any = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        if self._scope is not None:
            self._scope.__exit__(None, None, None)
            self._scope = self.session = None

    def find(self, query) -> list:
        """The samples a query names, as `ratings.find_rateable` reads one: an exact path
        (whole, or under its library folder), else a fragment of its library path. A byte copy
        of a file the master holds is that file, a copy in a mirror folder is its original,
        and copies of each other are one target (the one rated before, if any), so a rating
        lands on what a build reads and two can't disagree over the same bytes.
        ValueError, in one line, when the database can't be read."""
        q, self.exact = (query or "").strip(), False
        try:
            if not q or not self._open():
                return []
            rows = self._rows(q)
            twins = self._copies({r.file_hash for r in rows if r.file_hash})
        except Exception as e:  # noqa: BLE001 (any failure to read it: one line, no traceback)
            first = (str(e).strip().splitlines() or [type(e).__name__])[0]
            raise ValueError(f"the library's database can't be read ({first})") from None
        out: dict = {}
        for r in rows:
            same = twins.get(r.file_hash) or [r]
            there = next((self._held[x.path] for x in same if x.path in self._held), None)
            if there:
                out.setdefault(there["src"], there)
                continue
            rated = next((x for x in [r, *same] if x.path in self._rated), None)
            if rated or MIRROR_ROOT_RE.search(_rel(r)):
                r = rated or next((x for x in same if not MIRROR_ROOT_RE.search(_rel(x))), r)
            out.setdefault(r.file_hash or r.path, dict(
                src=r.path, category=self._home(r.id), family=None, out=None, path=_rel(r), also=[],
                short=_rel(r), library=True, duration_s=r.duration_s,
                sample_rate=r.sample_rate, filled=self._filled))
        return list(out.values())

    def source(self, path) -> str | None:
        """The sample at one path, whole or under its library folder (a mirror folder's copy: its original);
        None when there's none, or two libraries hold one."""
        if not path or not self._open():
            return None
        rows, self.exact = self._rows(path, only=True), False
        if len(rows) != 1:
            return None
        r = rows[0]
        if MIRROR_ROOT_RE.search(_rel(r)):
            r = next((x for x in self._copies({r.file_hash} - {None}).get(r.file_hash, ()) if not MIRROR_ROOT_RE.search(_rel(x))), r)
        return r.path

    def _open(self) -> bool:
        from ..db.session import db_exists, session_scope
        if self.session is None and db_exists():
            self._scope = session_scope()
            self.session = self._scope.__enter__()
            from .ratings import load_store, rateable
            self._rated = set(load_store()["ratings"])
            targets = rateable(self.master_dir) if self._targets is None else self._targets
            self._held, self._filled = {t["src"]: t for t in targets}, {t["category"] for t in targets}
        return self.session is not None

    def _rows(self, q, only=False) -> list:
        from sqlalchemy import or_

        from .curate.fetch import _not_missing
        from .ratings import _norm
        absq = os.path.abspath(os.path.expanduser(q))
        got = self.session.execute(_not_missing(self.session, _COLS.where(or_(
            Sample.path.in_({q, absq}), Sample.rel_path == q)))).all()
        if got or only:
            self.exact = bool(got)
            return got
        # LIKE takes more than the query does (a space, an underscore or a letter SQLite doesn't
        # fold stands for any text); what a master file's name would match on is then kept
        like = "%" + "%".join(re.sub(r"[^\x00-\x7f]+", "%", p.replace("!", "!!").replace("%", "!%"))
                              for p in q.replace("\\", "/").replace("_", " ").split()) + "%"
        nq, out = _norm(q), []
        for r in self.session.execute(_not_missing(self.session, _COLS.where(
                Sample.rel_path.ilike(like, escape="!"))).order_by(Sample.path)):
            if nq in _norm(_rel(r)):
                out.append(r)
                if len(out) == LIMIT:
                    break
        return out

    def _copies(self, hashes) -> dict:
        """{file hash: [rows]} of every sample with one of these hashes, by path."""
        from .curate.fetch import _not_missing
        out: dict = {}
        todo = sorted(hashes)
        for i in range(0, len(todo), 900):
            for r in self.session.execute(_not_missing(self.session, _COLS.where(
                    Sample.file_hash.in_(todo[i:i + 900]))).order_by(Sample.path)):
                out.setdefault(r.file_hash, []).append(r)
        return out

    def _home(self, sample_id) -> str | None:
        """The category the last build's routing gave a sample, or None."""
        from . import why_log
        if self._routes is None:
            self._routes = (why_log.read_routes(self.master_dir),)
        got = why_log.route_of(self._routes[0], sample_id) if self._routes[0] else None
        return got[1] if got else None


def _rel(r) -> str:
    return (r.rel_path or library_rel(r.path)).replace("\\", "/")


def lookup(lib: Library, query, targets) -> list:
    """The files a query names: the master's (find_rateable), else the library's. A whole
    library path is that very file, before a master file whose path only holds it."""
    from .ratings import find_rateable
    q = (query or "").strip()
    got = find_rateable(lib.master_dir, query, targets)
    if got and "/" in q and not any(q in (t["path"], t["src"], *t["also"]) for t in got):
        try:
            found = lib.find(query)
        except ValueError:                  # (the master's own files need no database)
            found = []
        got = found if found and lib.exact else got
    return got or lib.find(query)


def aim(target, verdict, move_to):
    """(target, move_to) as `ratings.set_ratings` takes them, for a rating on this target. A
    file in the master is as given. One outside it can be dropped, or kept: in the category
    named, else the home the last build gave it. ValueError, in one line, for a rating that
    can't be: a master file moved where it's too long to go, no category to keep it in, one the master leaves empty (verify would miss the Keep
    at every build), a file no build can put there, or a Misfiled (it isn't filed anywhere)."""
    from .ratings import _category_named
    if not target.get("library"):
        check_move(target, _category_named(move_to) if move_to else None)
        return target, move_to
    v = (verdict or "").strip().lower()
    if v == "misfiled":
        raise ValueError("it isn't in the master, so it isn't misfiled: rate it keep --to CATEGORY, or drop")
    if v != "keep":
        # (no category: it left no slot in one, so its set's other notes aren't refills of it)
        return dict(target, category=None), move_to
    cat = _category_named(move_to) if move_to else target.get("category")
    if move_to and cat is None:
        raise ValueError(f"no category {move_to!r}")
    if cat is None:
        raise ValueError("the last build recorded no category for it: say where it goes with "
                         "keep --to CATEGORY")
    if cat not in target["filled"]:
        raise ValueError(f"the master has no {cat} (off, or too few sounds): keep it in another category")
    why = never_in(target, cat)
    if why:
        raise ValueError(f"a build can't keep it in {cat}: {why}")
    return dict(target, category=cat), None


def check_move(target, category) -> None:
    """ValueError when a master file goes to a category that can't take a source that long: only one from
    a category that cuts its files (`cut_to`) can be over the limit."""
    from .rules import longest
    if not category or longest(target.get("category")) == longest(category) or longest(category) == float("inf"):
        return
    import soundfile as sf
    try:
        dur = sf.info(target["src"]).duration
    except Exception:
        return
    if dur > longest(category):
        raise ValueError(f"a build can't move it to {category}: its file is {dur:.0f} s long, over the {longest(category):.0f} s limit")


def never_in(target, category) -> str | None:
    """Why no build puts this file in this category even when it's rated Keep, or None: the
    checks a Keep doesn't beat (curate.gate._out_as_file), so that a Keep verify would then miss
    is refused when it's given."""
    from .curate_config import CATEGORIES
    from .limits import WAVE_MAX_DUR, WAVE_MIN_SAMPLES
    from .rules import is_ir, is_long_wavetable, is_preview, longest, style_excluded
    rel, dur = target["short"], target.get("duration_s")
    if is_ir(rel, target["src"]):
        return "it's a reverb impulse response"
    if is_preview(rel, target["src"]):
        return "it's a preset or kit preview"
    if is_long_wavetable(rel, dur):
        return "it's a wavetable for a wavetable synth"
    if dur and dur > longest(category):
        return f"it's {dur:.0f} s long, over the {longest(category):.0f} s limit"
    if category == "WAVES" and dur and not (
            dur <= WAVE_MAX_DUR and dur * (target.get("sample_rate") or 44100) >= WAVE_MIN_SAMPLES):
        return f"a wave is {WAVE_MIN_SAMPLES} samples to {WAVE_MAX_DUR:g} s long"
    ex = (CATEGORIES.get(category) or {}).get("path_exclude")
    word = style_excluded(rel, ex) if ex else None
    return f"the category leaves out {word!r}" if word else None

"""Ratings reach: how far a Drop or a Misfiled rating reaches.

A rating holds for its file, the file's editions and, with `--set`, its set (_rating_reach,
_rated_facts); _MisfiledIndex answers which category a misfiled file belongs in.
"""
from __future__ import annotations

import os
from collections import defaultdict

from sqlalchemy import func, select

from ...db.models import Sample
from ...metadata.rows import fetch, sample_select
from ...metadata import resolve as _resolve   # which source each value the build uses came from
from .. import identity as _id   # what counts as the same sound (four tiers)
from .. import state

from ..curate_config import CATEGORIES
from .notes import _number_root, _under_folder

NUMBERED = {"KICKS", "SNARES", "CLAPS", "HATS", "CYMBALS", "TOMS", "PERC", "DRUMLOOPS"}


class _MisfiledIndex:
    """Misfiled ratings with their reach (identity.Reach: the file's recording and editions,
    its multisample set, a set-wide rating's patch). categories(path, file_hash=, dur=)
    returns every category the file, a copy or edition of it, or its set was rated Misfiled
    in (a scattered set can be misfiled in two folders at once); category() returns one of
    them, else None. moved_out: the ones it left by a rating a later one replaced (ratings.moved_out).
    filed: the sounds you said are filed right (ratings.filed), which every other category is closed to."""

    def __init__(self, misfiled, reach=None, moved_out=None, filed=None):
        self.exact, self.moved_out, self.filed = dict(misfiled), moved_out or {}, filed or {}
        self.reach = reach if reach is not None else _id.Reach(misfiled=self.exact)

    def rated_by(self, path, category, file_hash=None, dur=None):
        """The file whose Misfiled rating keeps `path` out of `category`, for the why log:
        None when it's the file's own, else the rated copy's, edition's or set-mate's name;
        "@auto" (its own) or "@auto:<name>" (a copy's or edition's) for an automatic detection."""
        r = self.reach
        if self.exact.get(path) == category:
            return "@auto" if path in r.file_only else None
        got = [s for s in r._same(path, file_hash, dur, r.misf) if r.misf[s] == category]
        k = r.set_of(path)
        if k is not None:
            got += [s for s, c in r.misf.items() if c == category and r.set_of(s) == k and s not in r.file_only]
        if not got and r.misf_scoped:
            pk = _id.patch_key(path)
            got += [s for s, c in r.misf.items() if c == category and _id.patch_key(s) == pk]
        names = sorted((s in r.file_only, os.path.basename(s)) for s in got)
        if not names:
            return None
        return ("@auto:" if names[0][0] else "") + names[0][1]

    def categories(self, path, vec=None, file_hash=None, dur=None):
        if path in self.filed:
            return CATEGORIES.keys() - {self.filed[path]}
        out = self.reach.misfiled(path, file_hash, dur) | self.moved_out.get(path, set()) | self.moved_out.get(file_hash, set())
        c = self.exact.get(path)
        if c is not None:
            out.add(c)
        return out

    def category(self, path, vec=None, file_hash=None, dur=None):
        c = self.exact.get(path)
        if c is not None:
            return c
        cats = self.categories(path, file_hash=file_hash, dur=dur)
        return min(cats) if cats else None


def _misfiled_index(misfiled, emb_n=None, id2row=None, pid=None, filed=None):
    """A _MisfiledIndex over these Misfiled ratings, reaching as _rating_reach does (the
    set tier replaced the CLAP check, SIBLING_COS, that emb_n and id2row served)."""
    from ..ratings import moved_out
    return _MisfiledIndex(misfiled, _rating_reach(misfiled=misfiled) if misfiled else None, moved_out(), filed)


_REACH: dict = {}


def _rating_reach(misfiled=None, drops=None, scopes=None, auto=None):
    """identity.Reach over the stored ratings (or these: misfiled {source: category}, drops
    {source: the category rated in}, scopes {source: "set"}): each rated file's hash and
    length, and the multisample
    sets of its folder, read with their roots so numbers that track the pitch count
    (identity.set_keys), from the database; without one, by names. auto: the Misfiled
    sources that are automatic detections (ratings.auto_misfiled_srcs). Cached per process."""
    from ..ratings import auto_misfiled_srcs, drop_categories, misfiled_map, rating_scopes
    misfiled = misfiled_map() if misfiled is None else dict(misfiled)
    auto = (auto_misfiled_srcs() if auto is None else set(auto)) & set(misfiled)
    drops = drop_categories() if drops is None else dict(drops)
    scopes = rating_scopes() if scopes is None else dict(scopes)
    rated = sorted(set(drops) | set(misfiled))
    try:
        from ...db.session import db_exists, db_path_in_use
        where = str(db_path_in_use()) if db_exists() else None
    except Exception:
        where = None
    key = (where, tuple(sorted(misfiled.items())), tuple(sorted(drops.items())), tuple(sorted(scopes)),
           tuple(sorted(auto)))
    if key not in _REACH:
        with state.database():
            facts, members, copies = _rated_facts(rated) if where and rated else ({}, {}, {})
        _REACH.clear()
        _REACH[key] = _id.Reach(set(drops), misfiled, facts, members, drop_cats=drops, scopes=scopes,
                                file_only=auto, copies=copies)
    return _REACH[key]


def _levels(store_path=None):
    """How the sounds rated 3 and 2 reach the pool: level(path, file_hash, seconds) is "good",
    "fine" or None, over the rated file's recording and editions as a Drop reaches them. None
    when nothing is rated 3 or 2."""
    from ..ratings import levels
    return _reaching(levels(store_path))


def _leans(store_path=None):
    """How the ratings that only teach reach the pool, as _levels: 1 for a 4 or a 3, -1 for a 2 or a
    1, else None."""
    from ..ratings import leans
    return _reaching(leans(store_path))


def _knows(store_path=None) -> int | None:
    """The number of the last line of the answer log that these ratings hold (answers.py), or None without one."""
    from ..ratings import load_store
    store = load_store(store_path)
    return max((r.get("back") or r["n"] for sect in ("ratings", "taught") for r in store.get(sect, {}).values() if "n" in r), default=None)


def _low_since(category, store_path=None):
    """Which of the pool's sounds you've rated 2 or 1 since the latest archived build, reaching as _levels: True or
    None. What counts is what that build knew: an answer the log took in after it is new, whenever you gave it, and so
    is one an undo brought back. A build or a rating from before the log goes by time. None with no such build or
    nothing new."""
    from ..ratings import _by_sound, _when
    from .sticky import _previous, _previous_start
    start = _when(dict(rated_at=_previous_start(category)))
    if not start:
        return None
    store, knew = _by_sound(store_path), _previous(category).get("knew")
    low = {s: r for s, r in store.get("taught", {}).items() if r["stars"] < 3 and s not in store["ratings"]}
    low.update({s: r for s, r in store["ratings"].items() if r.get("verdict") in ("fine", "drop")})
    return _reaching({s: True for s, r in low.items() if ((r.get("back") or r["n"]) > knew if knew and "n" in r else _when(r) > start)})


def _patch_leans(rec, category, store_path=None) -> dict:
    """{path: -1} of a category's candidates whose patch (packs/patches.py) you gave a 2 or a 1 that only
    teaches, whichever key or take you heard. rec: the candidates, with what the ratings say of each
    (lean, level). One with a rating of its own keeps it, a patch with a file you liked has no say, and
    neither has a drum's, a loop's or a wave's name, where a number tells two sounds apart."""
    from ...places import library_rel
    from .. import patches
    from ..ratings import leans, keep_pins, levels
    if not category or category in NUMBERED or CATEGORIES.get(category, {}).get("kind") in ("loop", "waves"):
        return {}
    said = leans(store_path)
    if -1 not in said.values():
        return {}
    liked = {s for s, n in said.items() if n > 0} | set(keep_pins(store_path)) \
        | {s for s, n in (levels(store_path) or {}).items() if n == "good"} \
        | {d["path"] for d in rec if (d.get("lean") or 0) > 0 or d.get("level") == "good"}
    low = {s for s, n in said.items() if n < 0}
    rels = {p: library_rel(p) for p in {*(d["path"] for d in rec), *low, *liked, *_folder_mates(low)}}
    of = patches.table(rels.values())

    def patch(p):
        return of[rels[p]][0] if patches.keyed(rels[p], of[rels[p]]) else None
    no = {patch(p) for p in low} - {patch(p) for p in liked} - {None}
    return {d["path"]: -1 for d in rec if not d.get("lean") and not d.get("level") and patch(d["path"]) in no}


_MATES: dict = {}


def _folder_mates(paths) -> set:
    """Every library file in the folders of these: whether closing numbers are keys is read off the whole
    series ("Blip 01" to "Blip 40"), not the part of it that is a candidate."""
    from sqlalchemy import or_
    from ...db.session import db_exists, db_path_in_use, session_scope
    folders = tuple(sorted({os.path.dirname(p) for p in paths}))
    if not db_exists():
        return set()
    key = (str(db_path_in_use()), folders)
    if key not in _MATES:               # (every melodic category of a process asks the same)
        want, out = set(folders), set()
        with state.database(), session_scope() as s:
            for i in range(0, len(folders), 200):
                q = select(Sample.path).where(or_(*[_under_folder(f) for f in folders[i:i + 200]]))
                out |= {p for p in s.execute(q).scalars() if os.path.dirname(p) in want}
        _MATES.clear()
        _MATES[key] = out
    return _MATES[key]


def _reaching(said):
    """{source: what was said of it} as a function of a file (path, file_hash, seconds), or None."""
    if not said:
        return None
    from ...db.session import db_exists
    with state.database():
        facts, _members, copies = _rated_facts(sorted(said), sets=False) if db_exists() else ({}, {}, {})
    reach = _id.Reach(said, facts=facts, copies=copies)

    def level(path, file_hash=None, dur=None):
        return said.get(reach.dropped(path, file_hash, dur))
    return level


def _rated_facts(rated, sets=True):
    """({source: (file hash, seconds)} of these rated sources, {path: set key} of every file in
    their folders, identity.set_keys on the roots the build reads for them: _number_root,
    {file hash: [rated sources]} of the library's editions of them whose bytes another file
    shares), from the database. sets: False reads no folder, for a reader of no set ({})."""
    from sqlalchemy import or_
    from ...db.session import session_scope
    facts, rows = {}, []
    folders = sorted({os.path.dirname(p) for p in rated})
    want = set(folders)
    with session_scope() as s:
        for i in range(0, len(rated), 900):
            for r in s.execute(select(Sample.path, Sample.file_hash, Sample.duration_s)
                               .where(Sample.path.in_(rated[i:i + 900]))):
                facts[r[0]] = (r[1], r[2])
        q0 = sample_select("path", "base_note", "base_note_confidence", "own_root_midi", session=s)
        for i in range(0, len(folders) if sets else 0, 200):
            q = q0.where(or_(*[_under_folder(f)
                               for f in folders[i:i + 200]]))
            rows += [r for r in fetch(s, q) if os.path.dirname(r.path or "") in want]
        # a byte copy of an edition under another name is that recording too: only an edition
        # whose hash another file shares can have one, so only those rows are read
        by_ed = defaultdict(list)
        for p in rated:
            by_ed[_id.edition_key(p)].append(p)
        names, vendors, vend = {k[1] for k in by_ed if k[1]}, {k[0] for k in by_ed}, {}
        shared = select(Sample.file_hash).where(Sample.file_hash.is_not(None)) \
            .group_by(Sample.file_hash).having(func.count() > 1)
        copies: dict = defaultdict(list)
        for path, h, dur in s.execute(select(Sample.path, Sample.file_hash, Sample.duration_s)
                                      .where(Sample.file_hash.in_(shared))):
            d = path.rpartition("/")[0]      # (the vendor read once a folder: a cheap first pass)
            if d not in vend:
                vend[d] = _id.vendor_of(path)
            if vend[d] not in vendors or _id.edition_name(path) not in names:
                continue
            for src in by_ed.get(_id.edition_key(path), ()):
                if h != facts.get(src, (None,))[0] and _id.editions(src, path, facts.get(src, (None, None))[1], dur):
                    copies[h].append(src)
    members = {p: k for p, k in _id.set_keys(
        (r.path, _number_root({"tune": _resolve.root(r).value, "own_root": getattr(r, "own_root_midi", None)}))
        for r in rows).items() if k is not None}
    return facts, members, dict(copies)

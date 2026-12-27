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

from .notes import _number_root, _under_folder


class _MisfiledIndex:
    """Misfiled ratings with their reach (identity.Reach: the file's recording and editions,
    its multisample set, a set-wide rating's patch). categories(path, file_hash=, dur=)
    returns every category the file, a copy or edition of it, or its set was rated Misfiled
    in (a scattered set can be misfiled in two folders at once); category() returns one of
    them, else None."""

    def __init__(self, misfiled, reach=None):
        self.exact = dict(misfiled)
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
        out = self.reach.misfiled(path, file_hash, dur)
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


def _misfiled_index(misfiled, emb_n=None, id2row=None, pid=None):
    """A _MisfiledIndex over these Misfiled ratings, reaching as _rating_reach does (the
    set tier replaced the CLAP check, SIBLING_COS, that emb_n and id2row served)."""
    if not misfiled:
        return _MisfiledIndex({})
    return _MisfiledIndex(misfiled, _rating_reach(misfiled=misfiled))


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
        try:
            facts, members, copies = _rated_facts(rated) if where and rated else ({}, {}, {})
        except Exception:               # a database this can't read: by names, as without one
            facts, members, copies = {}, {}, {}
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


def _reaching(said):
    """{source: what was said of it} as a function of a file (path, file_hash, seconds), or None."""
    if not said:
        return None
    try:
        from ...db.session import db_exists
        facts, _members, copies = _rated_facts(sorted(said)) if db_exists() else ({}, {}, {})
    except Exception:               # a database this can't read: by names, as _rating_reach does
        facts, copies = {}, {}
    reach = _id.Reach(said, facts=facts, copies=copies)

    def level(path, file_hash=None, dur=None):
        return said.get(reach.dropped(path, file_hash, dur))
    return level


def _rated_facts(rated):
    """({source: (file hash, seconds)} of these rated sources, {path: set key} of every file in
    their folders, identity.set_keys on the roots the build reads for them: _number_root,
    {file hash: [rated sources]} of the library's editions of them whose bytes another file
    shares), from the database."""
    from sqlalchemy import or_
    from ...db.session import session_scope
    facts, rows = {}, []
    folders = sorted({os.path.dirname(p) for p in rated})
    with session_scope() as s:
        for i in range(0, len(rated), 900):
            for r in s.execute(select(Sample.path, Sample.file_hash, Sample.duration_s)
                               .where(Sample.path.in_(rated[i:i + 900]))):
                facts[r[0]] = (r[1], r[2])
        q0 = sample_select("path", "base_note", "base_note_confidence", "own_root_midi", session=s)
        for i in range(0, len(folders), 200):
            q = q0.where(or_(*[_under_folder(f)
                               for f in folders[i:i + 200]]))
            rows += [r for r in fetch(s, q) if os.path.dirname(r.path or "") in set(folders)]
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

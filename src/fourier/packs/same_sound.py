"""Files that are one sound: exactly the same samples at the same rate, whatever the file, its name or its header.

What you say of one you say of all: builds and verify read your ratings through one_sound. ratings.json keeps
each answer on the file you gave it on.
"""
from __future__ import annotations

from collections import defaultdict

SAME_COS = 0.999            # two files under this (CLAP) are never read to be compared

_KNOWN: dict = {}           # the last paths asked for -> what copies said (a build's workers get their parent's)


def copies(paths) -> dict:
    """{file: every library file with exactly its audio, itself included} of the sounds of these paths that have more than one."""
    from ..db.session import db_exists, db_path_in_use
    if not db_exists():
        return {}
    key = str(db_path_in_use()), frozenset(paths)
    if key not in _KNOWN:
        found = _find(key[1])
        _KNOWN.clear()
        _KNOWN[key] = found
    return _KNOWN[key]


def _find(paths) -> dict:
    import numpy as np
    from sqlalchemy import select

    from ..db.models import Sample
    from ..db.session import session_scope
    from ..digest import same_audio
    from .curate.prompts import load_index
    from .state import database
    try:
        ids, emb = load_index()
    except (RuntimeError, OSError, ValueError):         # (nothing is analyzed: no build could pick a copy)
        return {}
    row = {int(i): k for k, i in enumerate(ids)}
    by_length = defaultdict(list)
    with database(), session_scope() as s:
        for i, path, h, dur in s.execute(select(Sample.id, Sample.path, Sample.file_hash, Sample.duration_s)):
            if i in row and dur:
                by_length[round(dur, 3)].append((path, h, row[i]))
    out = {}
    for files in by_length.values():
        mine = [f for f in files if f[0] in paths]
        if not mine or len(files) < 2:
            continue
        V = np.stack([emb[k] for _p, _h, k in files]).astype("float32")
        V /= np.linalg.norm(V, axis=1, keepdims=True) + 1e-9
        for path, h, k in mine:
            v = emb[k] / (np.linalg.norm(emb[k]) + 1e-9)
            got = {p for (p, g, _k), cos in zip(files, V @ v) if p == path or h and g == h or cos > SAME_COS and same_audio(path, p)}
            if len(got) > 1:
                out.update(dict.fromkeys(got, got))
    return out


def one_sound(store, sitting=None) -> dict:
    """These ratings (ratings.load_store) with the last thing you said of each sound said of every file of it. Only a
    Misfiled in another category than the last answer's stays beside it. A Keep pins one file: the pick of the last build,
    which so keeps its place, or the file you rated where none is. sitting: {path: category} of the picks, the latest
    archived build's when None."""
    from .ratings import _when
    R, T = dict(store["ratings"]), dict(store.get("taught") or {})
    same = copies({*R, *T})
    done: set = set()
    for path in sorted(same):
        if path in done:
            continue
        files = sorted(same[path])
        done.update(files)
        when = {p: max((_when(e), e.get("n") or 0) for e in (R.get(p), T.get(p)) if e) for p in files if p in R or p in T}
        last = max(when, key=lambda p: (when[p], p))
        said, taught = R.get(last), T.get(last)
        category = {**(taught or {}), **(said or {})}.get("category")
        for p in files:
            T.pop(p, None)
            if p in R and (p == last or R[p]["verdict"] != "misfiled" or R[p]["category"] == category):
                del R[p]
        if said and (said["verdict"] == "keep" or said.get("target")):
            if sitting is None:
                from .curate.sticky import _previous_places
                sitting = _previous_places()
            at = [p for p in files if p in sitting]
            files = [last] if last in at or not at else sorted(at, key=lambda p: (sitting[p] != category, p))[:1]
        elif said and said["verdict"] == "misfiled":            # (it reaches as every Misfiled does: identity.Reach)
            files = [last]
        for p in files:
            if said:
                R.setdefault(p, said)
            if taught:
                T[p] = taught
    return {**store, "ratings": R, "taught": T}

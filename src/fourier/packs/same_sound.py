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
    """These ratings (ratings.load_store) with each sound's last stars said of every file of it, and its last filing.

    Stars never move a pick: a Keep on another file of it pins the pick where it sits. A Misfiled speaks of its own
    category: the later of it and the stars given there counts, and stars given elsewhere stay. One that names where the
    sound goes moves it there, until a later filing. sitting: {path: category} of the picks, the latest archived build's
    when None. "misfiled" holds the Misfileds, {file: category}, since a file can have stars as well."""
    from .ratings import _when
    R, T = dict(store["ratings"]), dict(store.get("taught") or {})
    same = copies({*R, *T})
    done: set = set()
    out: dict = {}
    for path in sorted(same):
        if path in done:
            continue
        files = sorted(same[path])
        done.update(files)
        said, taught = ({p: X.pop(p) for p in files if p in X} for X in (R, T))
        filed = {p: said.pop(p) for p in list(said) if said[p]["verdict"] == "misfiled"}
        at = lambda e: (_when(e), e.get("n") or 0)       # noqa: E731
        stars = {p: max(at(e) for e in (said.get(p), taught.get(p)) if e) for p in files if p in said or p in taught}
        where = {p: (said.get(p) or taught[p]).get("category") for p in stars}
        stars = {p: t for p, t in stars.items() if not any(f["category"] == where[p] and at(f) > t for f in filed.values())}
        last = max(stars, key=lambda p: (stars[p], p), default=None)
        mine = said.get(last) or {}
        filed = {p: f for p, f in filed.items() if f.get("target") or last is None or f["category"] != where[last] or at(f) > stars[last]}
        move = max((p for p, f in filed.items() if f.get("target") and not any(g["category"] == f["target"] and at(g) > at(f) for g in filed.values())
                    and (last is None or mine.get("verdict") == "keep" or at(f) > stars[last])), key=lambda p: (at(filed[p]), p), default=None)
        out.update({p: f["category"] for p, f in filed.items() if p != move})
        if move or mine.get("verdict") == "keep":
            if sitting is None:
                from .curate.sticky import _previous_places
                sitting = _previous_places()
            own = move or last
            category = filed[move]["target"] if move else where[last]
            picks = sorted((p for p in files if p in sitting), key=lambda p: (p != own, sitting[p] != category, p))
            seat = picks[0] if picks else own
            if not move and seat != own and sitting[seat] not in {f["category"] for f in filed.values()}:
                category = sitting[seat]
            R[seat] = filed[move] if move else {**mine, "category": category}
            files = [seat]
        elif mine:
            R.update(dict.fromkeys(files, mine))
        if last in taught:
            T.update(dict.fromkeys(files, taught[last]))
    return {**store, "ratings": R, "taught": T, "misfiled": out}

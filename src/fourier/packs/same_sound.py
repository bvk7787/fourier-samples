"""Files that are one sound: exactly the same samples at the same rate, whatever the file, its name or its header.

What you say of one you say of all: builds and verify read your ratings through one_sound. Each answer
stays on the file you gave it on.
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


def one_sound(store, picked=None) -> dict:
    """These ratings (ratings.load_store) with every answer on a file of a sound counting as if you had given it on the
    sound's pick: the last rating stands, and what only teaches stands beside it (or in its place, as in the answer log). Stars never move a pick: they rate it
    where it sits. A Misfiled that names a category moves it. One out of another category than the pick's says that file
    doesn't belong there, and nothing of the pick.

    The picks are the latest archived build's, or these (picked: the files of a master, for verify); one that build didn't
    have is where its last stars put it. "misfiled" holds the Misfileds a file keeps beside its rating, {file: category}.
    A category the sound was moved out of (moved_out, which only the answer log has) is closed to all its files, until a
    later answer puts one back there.

    "right" is where you said the sound is filed right, on all its files, until a later answer moves it or shuts that
    category. Its stars count there. "held" is on all its files too."""
    from .curate.sticky import _previous_places
    from .ratings import _when
    R, T, M, F = (dict(store.get(k) or {}) for k in ("ratings", "taught", "moved_out", "right"))
    H = dict(store.get("held") or {})
    out, done = {}, set()
    for path in sorted(same := copies({*R, *T, *M, *F, *H})):
        if path in done:
            continue
        files = sorted(same[path])
        done.update(files)
        H.update(dict.fromkeys(files, next(H[p] for p in files if p in H)) if any(p in H for p in files) else {})
        said, taught, gone, right = ({p: X.pop(p) for p in files if p in X} for X in (R, T, M, F))
        stays = max(right.values(), key=lambda e: e["n"], default=None)
        moves = lambda e, to: e["verdict"] == "misfiled" and e.get("target") not in (None, to)     # noqa: E731
        if stays:
            at_home = stays["category"]
            if any(e["n"] > stays["n"] and moves(e, None) for e in said.values()) \
                    or any(g["n"] > stays["n"] and at_home in g["categories"] for g in gone.values()):
                stays = None
            else:                       # (what moved it before, or shut that category, no longer counts, nor what that replaced)
                over = max((e["n"] for e in said.values() if moves(e, at_home) or e["verdict"] == "misfiled" and e["category"] == at_home), default=0)
                said, taught = ({p: e for p, e in X.items() if e["n"] > over} for X in (said, taught))
                F.update(dict.fromkeys(files, stays))
        # (the later line of the answer log, or the later time where some of them aren't in it)
        lines = all(e.get("n") for e in (*said.values(), *taught.values()))
        at = lambda e: e["n"] if lines else _when(e)     # noqa: E731, B023
        if taught:
            T.update(dict.fromkeys(files, max(taught.items(), key=lambda t: (at(t[1]), t[0]))[1]))
        sits = _previous_places()
        order = sorted(said, key=lambda p: (at(said[p]), p))
        wrong = {p: said[p]["category"] for p in said if said[p]["verdict"] == "misfiled" and not said[p].get("target")}
        stars = [said[p]["category"] for p in order if said[p]["verdict"] != "misfiled"]
        pick = min((p for p in files if p in (sits if picked is None else picked)), key=lambda p: (sits.get(p) not in stars[-1:], p), default=None)
        home = stays["category"] if stays else sits.get(pick) or (stars[-1] if stars else wrong.get(order[-1]) if order else None)
        if gone:
            into = [(e.get("target") if e.get("verdict") == "misfiled" else home, e.get("n") or 0) for e in (*said.values(), *taught.values())]
            into += [(stays["category"], stays["n"])] if stays else []
            if shut := {c for g in gone.values() for c in g["categories"] if not any(c == to and n > g["n"] for to, n in into)}:
                M.update(dict.fromkeys(files, {"categories": sorted(shut), "hash": None}))
        order = [p for p in order if wrong.get(p, home) == home]
        out.update({p: c for p, c in wrong.items() if c != home})
        if not order:
            continue
        last = said[order[-1]]
        # (in the log a later 3 or 2 replaces a rating of the same file, though it only teaches: answers.py)
        if lines and taught and max(e["n"] for e in taught.values()) > last["n"] and (last["verdict"] != "misfiled" or last["category"] == home):
            continue
        if order[-1] in wrong:
            out.update(dict.fromkeys(files, home))
        if last["verdict"] != "misfiled":
            last = {**last, "category": home}
        R.update(dict.fromkeys(files if last["verdict"] in ("good", "fine", "drop") else [pick or order[-1]], last))
    R.update({p: {**R[p], "category": e["category"]} for p, e in F.items() if p in R and R[p]["verdict"] != "misfiled"})
    return {**store, "ratings": R, "taught": T, "moved_out": M, "right": F, "held": H, "misfiled": out}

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
    sound's pick: the last stars stand, and so does the last word on where it belongs. Stars never move a pick: they rate it where it sits. A 4 is on the pick (or its own
    file where there's none), and a 3, a 2 or a 1 on every file of the sound. A Misfiled that names a category moves the
    pick, and the stars go with it. One out of another category than the pick's says that file doesn't belong there, and nothing of the pick.

    The picks are the latest archived build's, or these (picked: the files of a master, for verify); one that build didn't
    have is where its last stars put it, on a file outside the mirror folders if one holds the sound. A category the sound was moved out
    of (moved_out, which only the answer log has) is closed to all its files, until a later move or filing puts one back there.

    "right" is where you said the sound is filed right, on all its files, until a later answer moves it or shuts that
    category. Its stars count there. "held" is on all its files too."""
    from ..places import library_rel
    from .curate.sticky import _previous_places
    from .curate_config import MIRROR_ROOT_RE
    from .ratings import _by_line
    mirror = lambda p: bool(MIRROR_ROOT_RE.search(library_rel(p)))         # noqa: E731
    R, X, M, F, H = (dict(store.get(k) or {}) for k in ("ratings", "misfiled", "moved_out", "right", "held"))
    done: set = set()
    for path in sorted(same := copies({*R, *X, *M, *F, *H})):
        if path in done:
            continue
        files = sorted(same[path])
        done.update(files)
        H.update(dict.fromkeys(files, next(H[p] for p in files if p in H)) if any(p in H for p in files) else {})
        said, wrong, gone, right = ({p: S.pop(p) for p in files if p in S} for S in (R, X, M, F))
        stays = max(right.values(), key=lambda e: e["n"], default=None)
        if stays:
            at_home = stays["category"]
            if any(e["n"] > stays["n"] and e.get("target") for e in wrong.values()) \
                    or any(g["n"] > stays["n"] and at_home in g["categories"] for g in gone.values()):
                stays = None
            else:                       # (what moved it before, or shut that category, no longer counts)
                over = max((e["n"] for e in wrong.values() if e.get("target") not in (None, at_home) or e["category"] == at_home), default=0)
                wrong = {p: e for p, e in wrong.items() if e["n"] > over}
                F.update(dict.fromkeys(files, stays))
        at = _by_line([*said.values(), *wrong.values()])
        last = lambda S: max(S, key=lambda p: (at(S[p]), p), default=None)     # noqa: E731, B023
        rated, sits = last(said), _previous_places()
        stars = said[rated]["category"] if rated else None
        pick = min((p for p in files if p in (sits if picked is None else picked)), key=lambda p: (sits.get(p) != stars, p), default=None)
        home = stays["category"] if stays else sits.get(pick) or stars or (wrong[last(wrong)]["category"] if wrong else None)
        if gone:
            into = [(e.get("target"), e.get("n") or 0) for e in wrong.values()]
            into += [(stays["category"], stays["n"])] if stays else []
            if shut := {c for g in gone.values() for c in g["categories"] if not any(c == to and n > g["n"] for to, n in into)}:
                M.update(dict.fromkeys(files, {"categories": sorted(shut), "hash": None}))
        seat = lambda p: p if not mirror(p) else next((q for q in files if not mirror(q)), p)        # noqa: E731, B023
        # (a file's own, out of another category than the pick's, says nothing of the pick)
        X.update({p: e for p, e in wrong.items() if not e.get("target") and e["category"] != home})
        moved = last({p: e for p, e in wrong.items() if p not in X})
        if moved:
            e = {k: v for k, v in wrong[moved].items() if k != "target"}
            if (to := last({p: w for p, w in wrong.items() if w.get("target")})) and any(
                    w["category"] == wrong[to]["target"] and at(w) > at(wrong[to]) for w in wrong.values()):
                to = None               # (you moved it there, and it's no such sound either)
            if e["category"] == home:
                X.update(dict.fromkeys(files, e))
            # (no such sound where it sits: the stars count where you gave them, if that's another category)
            home = wrong[to]["target"] if to else stars if stars != e["category"] else None
            if to:
                X[pick or seat(moved)] = {**e, "target": home}
        if rated:
            e = {**said[rated], "category": home}
            R.update(dict.fromkeys([pick or seat(rated)] if e["stars"] == 4 else files, e))
    R.update({p: {**R[p], "category": e["category"]} for p, e in F.items() if p in R})
    return {**store, "ratings": R, "misfiled": X, "moved_out": M, "right": F, "held": H}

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
    sound's pick: the last stars stand. They never move a pick: they rate it where it sits. A 4 is on the pick (or its own
    file where there's none), and a 3, a 2 or a 1 on every file of the sound. A Misfiled that names a category moves the
    pick, and keeps a 3 or a 2 beside it. One out of another category than the pick's says that file doesn't belong there, and nothing of the pick.

    The picks are the latest archived build's, or these (picked: the files of a master, for verify); one that build didn't
    have is where its last stars put it. A category the sound was moved out of (moved_out, which only the answer log has) is
    closed to all its files, until a later answer puts one back there.

    "right" is where you said the sound is filed right, on all its files, until a later answer moves it or shuts that
    category. Its stars count there. "held" is on all its files too."""
    from .curate.sticky import _previous_places
    from .ratings import _by_line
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
            else:                       # (what moved it before, or shut that category, no longer counts, nor what that replaced)
                over = max((e["n"] for e in wrong.values() if e.get("target") not in (None, at_home) or e["category"] == at_home), default=0)
                said, wrong = ({p: e for p, e in S.items() if e["n"] > over} for S in (said, wrong))
                F.update(dict.fromkeys(files, stays))
        at = _by_line([*said.values(), *wrong.values()])
        last = lambda S: max(S, key=lambda p: (at(S[p]), p), default=None)     # noqa: E731, B023
        rated, sits = last(said), _previous_places()
        stars = said[rated]["category"] if rated else None
        pick = min((p for p in files if p in (sits if picked is None else picked)), key=lambda p: (sits.get(p) != stars, p), default=None)
        home = stays["category"] if stays else sits.get(pick) or stars or (wrong[last(wrong)]["category"] if wrong else None)
        if gone:
            into = [(home, e.get("n") or 0) for e in said.values()] + [(e.get("target"), e.get("n") or 0) for e in wrong.values()]
            into += [(stays["category"], stays["n"])] if stays else []
            if shut := {c for g in gone.values() for c in g["categories"] if not any(c == to and n > g["n"] for to, n in into)}:
                M.update(dict.fromkeys(files, {"categories": sorted(shut), "hash": None}))
        # (a file's own, out of another category than the pick's, says nothing of the pick)
        X.update({p: e for p, e in wrong.items() if not e.get("target") and e["category"] != home})
        moved = last({p: e for p, e in wrong.items() if p not in X})
        if moved and rated:             # (the later answer stands, but a 3 or a 2 in another category doesn't say the sound isn't moved)
            since = [e["stars"] for e in said.values() if at(e) >= at(wrong[moved])]
            if not since:
                rated = None
            elif {4, 1} & {*since} or wrong[moved]["category"] == home:
                moved = None
        if moved:
            X.update({pick or moved: wrong[moved]} if wrong[moved].get("target") else dict.fromkeys(files, wrong[moved]))
        if rated:
            e = {**said[rated], "category": home}
            R.update(dict.fromkeys([pick or rated] if e["stars"] == 4 else files, e))
    R.update({p: {**R[p], "category": e["category"]} for p, e in F.items() if p in R})
    return {**store, "ratings": R, "misfiled": X, "moved_out": M, "right": F, "held": H}

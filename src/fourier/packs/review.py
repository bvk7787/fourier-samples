"""Second opinions: the sounds you said are filed right that a rule would have put somewhere else."""
from __future__ import annotations

from collections import defaultdict

import numpy as np


def _centroids(entries, vecs) -> dict:
    """{category: the unit mean of its entries' CLAP vectors}."""
    by_cat = defaultdict(list)
    for e in entries:
        by_cat[e["category"]].append(e)
    cents = {}
    for c, es in by_cat.items():
        V = [vecs[e["src"]] for e in es if e["src"] in vecs]
        if V:
            m = np.mean(V, axis=0)
            cents[c] = m / (np.linalg.norm(m) + 1e-9)
    return cents


SECOND_OPINIONS = "_second_opinions"       # its name beside the why logs: why_log.read(master, SECOND_OPINIONS)


def save_second_opinions(out_dir, man) -> None:
    """Save, beside the why logs of the build whose manifest this is, each sound you said is filed right that a rule would
    have put in another category: {"generated", "sounds": [{sound, out, filed, wants, rule, margin}]}, one a sound (its
    file in the master, if it has one), largest margin first. rule: one of why.py's, or "detector" (a stored guess
    of the misfile detector). margin: how much closer the sound is to the other category than to its own by CLAP (under 0:
    it's closer to its own), or None."""
    from . import why_log
    from .curate.sticky import _sample_ids
    from .ratings import filed, load_store, one_sounds
    at = filed()
    if not at and why_log.read(out_dir, SECOND_OPINIONS) is None:
        return
    entries = [dict(src=e["src"], category=cat, out=e["out"]) for cat, cd in man.get("categories", {}).items() for e in cd.get("entries", [])]
    out = {e["src"]: f"{e['category']}/{e['out']}" for e in entries}
    guessed, routes, found = load_store()["auto_misfiled"], why_log.Routes(why_log.folder(out_dir) / why_log.ROUTES), []
    for p, sid in _sample_ids(at).items():
        route = why_log.route_of(routes, sid)
        if route and route[0] == "filed" and route[2]:
            found.append((p, *route[2]))
        if (g := guessed.get(p)) and g.get("category") == at[p] and g.get("other") not in (None, at[p]):
            found.append((p, "detector", g["other"]))
    vecs = _load_vectors([*out, *(p for p, _r, _w in found)]) if found else {}
    cents, same = _centroids(entries, vecs), one_sounds()

    def margin(p, wants):
        return round(float(vecs[p] @ cents[wants] - vecs[p] @ cents[at[p]]), 3) if p in vecs and {wants, at[p]} <= cents.keys() else None
    said = [dict(sound=p, out=out.get(p), filed=at[p], wants=wants, rule=rule, margin=margin(p, wants)) for p, rule, wants in found]
    strongest = lambda d: (d["margin"] is None, -(d["margin"] or 0), d["sound"])     # noqa: E731
    one: dict = {}
    for d in sorted(said, key=lambda d: (d["out"] is None, *strongest(d))):
        one.setdefault(min(same.get(d["sound"], [d["sound"]])), d)
    why_log.write(out_dir, SECOND_OPINIONS, {"generated": man["generated"], "sounds": sorted(one.values(), key=strongest)})


def _load_vectors(srcs):
    """{src: unit CLAP vector} for the given source paths."""
    from sqlalchemy import select
    from ..db.models import Sample
    from ..db.session import session_scope
    from .curate import load_index
    ids, emb = load_index()
    row = {int(i): r for r, i in enumerate(ids)}
    want = set(srcs)
    out = {}
    with session_scope() as s:
        for sid, path in s.execute(select(Sample.id, Sample.path)):
            if path in want and int(sid) in row:
                v = emb[row[int(sid)]].astype("float32")
                out[path] = v / (np.linalg.norm(v) + 1e-9)
    return out

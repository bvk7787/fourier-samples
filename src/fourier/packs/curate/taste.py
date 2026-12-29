"""What your ratings say about the drum loops you haven't rated.

Two numbers for each loop of the pool, once you've rated enough of them:

- `chance`: how likely you are to rate it 3 or 4, from the ratings of loops near its tempo, then
  of its vendor, then of its pack, and from its sound: a small model (CLAP) of what you liked, added
  in log-odds. The sound counts only when the model ranks your own ratings well on packs it never
  saw. It's what speaks for a pack you haven't rated, and tells a pack's loops apart.
- `weight`: what a loop counts for when the tempo ranges share the budget: its chance to ROOM_POWER,
  so that many long shots don't add up to a range you like (families._share_ranges).

Inside a folder the picks come off a shortlist of the likeliest loops (families._shortlist), spread
by sound.

A pack you like could then fill the category by its size alone, so none gives more than about
INSTRUMENT_PACK_MAX_SHARE of the budget (seat_packs). That only marks loops as not to be picked:
they stay in the pool that the folders and shares are read from, so those don't move with it.

A rating always comes first (families._by_rating), and no gate reads either number.
"""
from __future__ import annotations

from collections import Counter, defaultdict

import numpy as np

from ...places import library_rel
from .. import vendors as _vendors
from ..curate_config import INSTRUMENT_PACK_MAX_SHARE
from ..rules import pack_of
from .families import _allocate_budget, _limit_threads, _shortlist
from .fetch import _fetch_rows_by_id
from .gate import _mkrec, _spread_cap
from .notes import _held

MIN_RATED, MIN_EACH = 60, 15    # rated files a category needs, and of them 3-4s and 1-2s, before this acts
PULL = 4.0                      # a tempo, vendor or pack counts for itself once it has about this many ratings
TEMPO_WIDTH = 0.12              # octaves: loops this far apart in tempo speak for each other at 60%
ROOM_POWER = 1.5                # a loop's weight in the shares is its chance to this power: more room for the likely
MODEL_PARTS, MODEL_C, MODEL_MOST = 12, 0.03, 2.0     # its size, its caution, and the most it can say (log-odds)
MODEL_PASS, MODEL_PAIRS = 0.60, 100     # the share of close-tempo pairs it must rank right, and the fewest pairs
STAR_CAUTION = 3, 10, 30, 100, 300      # stars_above tries these ridge strengths, and keeps the best on held-out packs
STAR_SHARED = 0.5                       # what a rating says of a sound in another category, against 1 in its own


def _near(a, b):
    """How much ratings at the tempos `b` say about files at the tempos `a`: len(a) x len(b), 1 at
    the same tempo. Files with no tempo (one-shots) all speak for each other."""
    a, b = (np.array([x or np.nan for x in t], dtype=float) for t in (a, b))
    d = (np.log2(a)[:, None] - np.log2(b)[None, :]) / TEMPO_WIDTH
    return np.where(np.isnan(d), 1.0, np.exp(-0.5 * np.nan_to_num(d) ** 2))


def chances(files, rated, liked):
    """Each file's chance of a 3 or 4. files and rated: dicts with bpm, vendor and pack; liked: a
    bool per rated file. Each step starts from the one before and moves with its own ratings."""
    liked = np.asarray(liked, dtype=float)
    near = _near([f["bpm"] for f in files], [r["bpm"] for r in rated])
    p = np.full(len(files), liked.mean())
    for key in (None, "vendor", "pack"):
        w = near
        if key:
            w = near * np.array([[f[key] is not None and f[key] == r[key] for r in rated] for f in files])
        p = (w @ liked + PULL * p) / (w.sum(1) + PULL)
    return p


def _model(X, liked, Xall):
    """What the sound says of the rows Xall, in log-odds of a 3 or 4: logistic regression on the
    ratings, over the main parts of the sound (PCA of the pool)."""
    from sklearn.decomposition import PCA
    from sklearn.linear_model import LogisticRegression
    k = min(MODEL_PARTS, len(X) - 1, X.shape[1])
    pca = PCA(n_components=k, svd_solver="full").fit(Xall)
    A, B = pca.transform(X), pca.transform(Xall)
    mu, sd = A.mean(0), A.std(0) + 1e-9
    return LogisticRegression(C=MODEL_C, max_iter=2000).fit((A - mu) / sd, liked).decision_function((B - mu) / sd)


def _odds(p):
    p = np.clip(p, 0.01, 0.99)
    return np.log(p / (1 - p))


def model_test(X, stars, rated):
    """(share, pairs): of the pairs of one liked and one not liked file at close tempos, how many
    the model ranks right. Each file is scored by a model trained without its own pack's ratings."""
    liked = stars >= 3
    packs = [r["pack"] or r["vendor"] or i for i, r in enumerate(rated)]
    got = np.zeros(len(stars))
    for pk in sorted(set(map(str, packs))):
        out = np.array([str(p) == pk for p in packs])
        if out.all() or len(set(liked[~out])) < 2:
            return 0.0, 0
        got[out] = _model(X[~out], liked[~out], np.vstack([X[~out], X[out]]))[(~out).sum():]
    near = _near([r["bpm"] for r in rated], [r["bpm"] for r in rated]) >= 0.6
    pairs = near & liked[:, None] & ~liked[None, :]
    n = int(pairs.sum())
    right = (got[:, None] > got[None, :]) + 0.5 * (got[:, None] == got[None, :])
    return (float(right[pairs].mean()) if n else 0.0), n


def pack_numbers(packs):
    """A number for each sound's pack, from 0. A sound with no pack (None) is a pack of its own."""
    return np.unique([p or f"no pack {i}" for i, p in enumerate(packs)], return_inverse=True)[1]


def pack_folds(packs, n, rng):
    """A fold from 0 to n - 1 for each sound, dealt by whole packs: no pack is ever in two folds."""
    at = pack_numbers(packs)
    return rng.integers(0, n, at.max() + 1)[at]


def stars_above(X, stars, categories, packs, Xnew, new_categories):
    """How many stars above its category's average each new sound should get, from its sound alone:
    ridge regression on all four stars, one model for every category. No build uses it. It's the
    challenger in packs/contest.py."""
    average = {c: stars[categories == c].mean() for c in set(categories)}
    above = stars - np.array([average[c] for c in categories])
    mu, sd = X.mean(0), X.std(0) + 1e-9
    Z = (X - mu) / sd

    def alike(A, its_categories):
        same = np.asarray(its_categories)[:, None] == categories[None, :]
        return A @ Z.T / X.shape[1] * np.where(same, 1.0, STAR_SHARED)

    def fit(K, y, caution):
        return np.linalg.solve(K + caution * np.eye(len(y)), y)

    K, fold = alike(Z, categories), pack_folds(packs, 5, np.random.default_rng(0))

    def missed(caution):
        off = 0.0
        for f in set(fold):
            out = fold == f
            off += ((above[out] - K[np.ix_(out, ~out)] @ fit(K[np.ix_(~out, ~out)], above[~out], caution)) ** 2).sum()
        return off
    return alike((Xnew - mu) / sd, new_categories) @ fit(K, above, min(STAR_CAUTION, key=missed))


def pack_supply(rec):
    """{pack: its files that aren't rated 2}: those only fill what the others leave."""
    return Counter(_vendors.pack_key(r["path"]) for r in rec if r.get("level") != "fine")


def pack_limit(counts, budget):
    """The most files one pack may give the picks: INSTRUMENT_PACK_MAX_SHARE of the budget, or
    more where the other packs can't fill the rest. counts: files a pack (None: no pack, no limit)."""
    want = min(budget, sum(counts.values()))
    most = max(1, int(np.ceil(INSTRUMENT_PACK_MAX_SHARE * budget)))
    while sum(n if pack is None else min(n, most) for pack, n in counts.items()) < want:
        most += 1
    return most


def seat_packs(rec, emb_n, limit, whole=()):
    """{id: pack} of the pool's files left out so that no pack gives more than `limit`: its Keeps
    and the files of a band kept `whole` always stay (they can pass the limit), then its 3s, then
    the rest (its 2s last), each tempo range (`zone`) giving up the same share: the previous build's files
    first, then its likeliest, spread by sound. How many a range keeps doesn't depend on that build, but for
    the ones you rated 4 or 3, which stay past it."""
    packs, out = defaultdict(list), {}
    for r in rec:
        packs[_vendors.pack_key(r["path"])].append(r)

    def leave_out(rs, room, pack):
        if room < len(rs):
            some = [rs[p] for p in _shortlist(range(len(rs)), room, rs)] if room > 0 else []
            stay = {some[p]["id"] for p in _spread_cap(some, emb_n, room, ties=True)} if len(some) > room else {r["id"] for r in some}
            stay |= {r["id"] for r in rs if r.get("settled") or _held(r)}     # same ratings: the last build's files all stay
            out.update({r["id"]: pack for r in rs if r["id"] not in stay})
    for pack, rs in packs.items():
        if pack is None or len(rs) <= limit:
            continue
        rest = [r for r in rs if not r.get("pin") and _zone(r)[0] not in whole]
        room = max(0, limit - (len(rs) - len(rest)))
        good = [r for r in rest if r.get("level") == "good"]
        leave_out(good, room, pack)
        room = max(0, room - len(good))
        zones = defaultdict(list)
        for r in rest:
            if r.get("level") != "good":
                zones[_zone(r)].append(r)
        keys = sorted(zones, key=str)
        for z, n in zip(keys, _allocate_budget([len(zones[z]) for z in keys], room, 0, limit)):
            two = [r for r in zones[z] if r.get("level") == "fine"]
            new = [r for r in zones[z] if r.get("level") != "fine"]
            leave_out(new, n, pack)
            leave_out(two, max(0, n - len(new)), pack)
    return out


def _zone(r):
    return r.get("zone") or (None, 0)


def _facts(r):
    return dict(bpm=r.get("bpm_fold") or r.get("bpm"), vendor=r.get("vendor"), pack=_vendors.pack_key(r["path"]))


def read_ratings(rec, rated, stars, emb_n, budget):
    """Set `chance` and `weight` (what it counts for in the shares: the chance to ROOM_POWER, less
    for a pack over its limit) on the pool's records and return the log line, or None (and leave
    them out) when too little is rated. rated: records of the rated files; stars: their 1 to 4."""
    stars = np.asarray(stars, dtype=float)
    liked = stars >= 3
    if len(stars) < MIN_RATED or min(liked.sum(), (~liked).sum()) < MIN_EACH:
        return None
    files, known = [_facts(r) for r in rec], [_facts(r) for r in rated]
    p = chances(files, known, liked)
    X = np.stack([emb_n[r["row"]] for r in rated]).astype(np.float64)
    import sklearn.decomposition     # noqa: F401  (loaded before the limit, which only holds what's there)
    import sklearn.linear_model      # noqa: F401
    with _limit_threads():
        share, pairs = model_test(X, stars, known)
        used = share >= MODEL_PASS and pairs >= MODEL_PAIRS
        if used:
            z = _model(X, liked, np.stack([emb_n[r["row"]] for r in rec]).astype(np.float64)) - _odds(liked.mean())
            p = 1 / (1 + np.exp(-_odds(p) - np.clip(z, -MODEL_MOST, MODEL_MOST)))
    packs = Counter(f["pack"] for f in files)
    limit = pack_limit(pack_supply(rec), budget)
    for r, f, x in zip(rec, files, p):
        r["chance"] = round(float(x), 6)
        r["weight"] = r["chance"] ** ROOM_POWER * (1.0 if f["pack"] is None else min(1.0, limit / packs[f["pack"]]))
    return (f"room follows your {len(stars)} ratings ({int(liked.sum())} rated 3 or 4); the sound model ranks "
            f"{100 * share:.0f}% of {pairs} close pairs right, so it {'counts too' if used else 'sits out'}")


def rated_records(session, category, homes, support, id2row):
    """(records, stars) of the files rated 1 to 4 in this category, or homed there, that are
    scanned and have an embedding: what read_ratings learns from. A byte copy counts once."""
    from sqlalchemy import select

    from ...db.models import Sample
    from ..ratings import stars_by_source
    said = stars_by_source()
    if len(said) < MIN_RATED:
        return [], []
    ids, srcs = {}, sorted(said)
    for i in range(0, len(srcs), 900):
        ids.update({p: s for s, p in session.execute(
            select(Sample.id, Sample.path).where(Sample.path.in_(srcs[i:i + 900])))})
    mine = {sid: said[p][0] for p, sid in ids.items()
            if sid in id2row and category in (said[p][1], (homes or {}).get(sid))}
    if len(mine) < MIN_RATED:
        return [], []
    recs, stars, seen = [], [], set()
    for r in sorted(_fetch_rows_by_id(session, sorted(mine)), key=lambda r: r.id):
        if r.file_hash and r.file_hash in seen:
            continue
        seen.add(r.file_hash)
        rel = r.rel_path or library_rel(r.path)
        recs.append(_mkrec(r, pack_of(r.rel_path, r.path), rel, category, support, id2row))
        stars.append(mine[r.id])
    return recs, stars

"""Which drum hits a category takes, so that its picks lie evenly across the sounds in the library.

A category's surest hits (listen.py) are far more than it has places for, and they aren't spread
evenly: a drum machine sampled 500 ways is 500 of them. The steps after used to follow that. The
vendor cap kept a fixed draw of the biggest vendor, folders got places by their size and each folder
spread its picks over what was left in it, so the picks were as crowded as the files are.

Here each pick is the hit that brings the most sounds closer to a pick, where the sounds are every hit
the ear gives the category (at 0.5, not only the surest ones it picks from) with at most FOLDER_SEEN
counted from one source folder. The order is kept
(d["even"], 0 first): the vendor cap keeps these ahead of its draw, folders get places by how many
they hold, and a folder picks them in this order.

UNUSUAL_SHARE can set part of a category's budget aside for hits the ear is less sure of, and
KIT_ACOUSTIC_SHARE keeps a least part of it for the acoustic kit packs. NEAR_COPY_COS takes one of a
machine's hits that sound almost alike.
"""
from __future__ import annotations

import os
from collections import Counter, defaultdict
from heapq import heapify, heappop, heappush

import numpy as np

from ..curate_config import CATEGORIES, KIT_ACOUSTIC_SHARE, NEAR_COPY_COS, SHAKEN_SHARE, UNUSUAL_SHARE, VENDOR_MAX_SHARE
from .families import LEAN_WEIGHT, NEAR_DUP_COS, QUAL_WEIGHT, _fill, _limit_threads
from .machines import one_drum
from .copies import _both_liked
from .notes import _held, _pack_key2, _rating_rank, _stays, _tie

FOLDER_SEEN = 40        # the most files of one source folder that count as sounds to be near
SOUNDS_MAX = 6000       # the most sounds in all (a fixed draw of them)
SPARE = 0.3             # picks past the budget, for the ones a later step leaves out
VENDORS_MIN = 3         # a pool from fewer vendors has no vendor cap (gate._cap_vendor_share)
_BATCH = 64


def _nudge(d) -> float:
    """What a pick's gain is raised by, as families._medoid_cost lowers its cost (FAVORED_SOURCES never
    counts in a drum category)."""
    return 0.03 * ((d.get("sup") or 1) - 1) + QUAL_WEIGHT * (d.get("qual") or 0.0) - LEAN_WEIGHT * _tie(d)


def _own(d) -> bool:
    """A file you keep or rated 3, which no share holds back."""
    return bool(d.get("pin")) or not _rating_rank(d)


class _Spread:
    """Picks taken one at a time, each the one that brings the sounds closest to the picks so far."""

    def __init__(self, emb_n, order, vendor_most, shaken_most, alike=0.0):
        self.alike = alike                      # NEAR_COPY_COS of the category (0: none)
        self.emb_n, self.order, self.vendor_most, self.shaken_most = emb_n, order, vendor_most, shaken_most
        self.shaken = 0
        self.vendors: Counter = Counter()
        self.picks: list = []

    def sounds(self, recs) -> None:
        """What the next picks are to be near: these records' sounds, at most FOLDER_SEEN a folder."""
        by = defaultdict(list)
        for d in recs:
            by[os.path.dirname(d["path"] or "")].append(d)
        seen = [d for ds in by.values() for d in sorted(ds, key=self.order)[:FOLDER_SEEN]]
        seen = sorted(seen, key=self.order)[:SOUNDS_MAX]
        self.S = np.asarray(self.emb_n[[d["row"] for d in seen]], dtype=np.float32)
        self.far = np.full(len(seen), 2.0, np.float32)          # each sound's distance to its nearest pick
        for i in range(0, len(self.picks), 512):
            P = np.asarray(self.emb_n[[d["row"] for d in self.picks[i:i + 512]]], dtype=np.float32)
            self.far = np.minimum(self.far, 1 - (self.S @ P.T).max(1))

    def add(self, d) -> None:
        self.picks.append(d)
        self.vendors[d.get("vendor")] += 1
        self.shaken += bool(d.get("shaken")) and not _own(d)
        self.far = np.minimum(self.far, 1 - self.S @ np.asarray(self.emb_n[d["row"]], dtype=np.float32))

    def take(self, recs, n, capped=True, apart=None, new=False) -> None:
        """Up to n of recs, best first, no vendor past its share when capped, none closer (a CLAP cosine)
        than `apart` to a pick, which a later step would leave out as its copy, nor, when new, one that is
        a pick's own drum over again (_again). A gain only shrinks as picks
        are made, so one that is still the best after it's worked out again is the best of all."""
        recs = sorted(recs, key=self.order)
        if n <= 0 or not recs:
            return
        up = [1 + _nudge(d) for d in recs]

        def gains(some):
            X = np.asarray(self.emb_n[[recs[i]["row"] for i in some]], dtype=np.float32)
            return [(-float(g) * up[i], i, len(self.picks)) for i, g in zip(some, self._gain(X))]
        heap = [x for a in range(0, len(recs), _BATCH) for x in gains(range(a, min(a + _BATCH, len(recs))))]
        heapify(heap)                               # (the first of equals, in the fixed order)
        goal = len(self.picks) + n
        while heap and len(self.picks) < goal:
            stale = []
            while heap and len(stale) < _BATCH and (heap[0][2] != len(self.picks) or not self._open(recs[heap[0][1]], capped)):
                _g, i, _at = heappop(heap)
                if self._open(recs[i], capped):
                    stale.append(i)
            if stale:
                for x in gains(stale):
                    heappush(heap, x)
            elif heap:
                d = recs[heappop(heap)[1]]
                if (apart is None or not self._near(d, apart)) and not (new and self._again(d)):
                    self.add(d)

    def _like(self, d):
        """How alike a record sounds to each pick so far."""
        P = np.asarray(self.emb_n[[p["row"] for p in self.picks]], dtype=np.float32)
        return P @ np.asarray(self.emb_n[d["row"]], dtype=np.float32)

    def _near(self, d, cos) -> bool:
        return bool(self.picks) and bool(self._like(d).max() >= cos)

    def _again(self, d) -> bool:
        """Whether a pick is this record's drum over again: almost the same sound, from the same machine or
        pack (machines.one_drum). d["again"] keeps which. Never one you keep or rated 3."""
        return bool(self.alike and self.picks) and not _own(d) and self._said_again(d, self._like(d), self.picks)

    def _said_again(self, d, like, others) -> bool:
        same = [i for i in np.flatnonzero(like >= self.alike) if one_drum(d["path"], others[i]["path"]) and not _both_liked(d, others[i])]
        if same:
            d["again"] = others[max(same, key=lambda i: like[i])]["id"]
        return bool(same)

    def one_each(self, recs) -> None:
        """The same for the records no pass got round to, which a folder with room would take: one of each
        drum stays, the first in the order given."""
        recs = [d for d in recs if d.get("again") is None]
        if not self.alike or not recs:
            return
        seen = list(self.picks)
        E = np.empty((len(seen) + len(recs), self.S.shape[1]), dtype=np.float32)
        E[:len(seen)] = np.asarray(self.emb_n[[d["row"] for d in seen]], dtype=np.float32)
        for d in recs:
            v = np.asarray(self.emb_n[d["row"]], dtype=np.float32)
            if not self._said_again(d, E[:len(seen)] @ v, seen):
                E[len(seen)] = v
                seen.append(d)

    def _open(self, d, capped) -> bool:
        if d.get("shaken") and self.shaken >= self.shaken_most and not _own(d):
            return False
        v = d.get("vendor")
        return not capped or v is None or self.vendor_most is None or self.vendors[v] < self.vendor_most

    def _gain(self, X):
        """How much nearer each of X would bring the sounds, rounded so that a machine's last digits
        don't choose."""
        return np.round(np.maximum(self.far[:, None] - (1 - self.S @ X.T), 0).sum(0, dtype=np.float64), 3)


def _bands(category, recs, budget) -> list:
    """[(band, records, places)]: a category with fixed band shares spreads each band on its own, and what
    a band can't fill goes to the others; another category is one, None."""
    shares = CATEGORIES.get(category, {}).get("band_share")
    if not shares:
        return [(None, recs, budget)]
    here = {b: [d for d in recs if d.get("band") == b] for b in shares}
    here = {b: ds for b, ds in here.items() if ds}
    whole = sum(shares[b] for b in here) or 1.0
    want = {b: min(len(ds), int(round(budget * shares[b] / whole))) for b, ds in here.items()}
    for b in sorted(here, key=lambda b: -shares[b]):
        want[b] = min(len(here[b]), want[b] + max(0, budget - sum(want.values())))
    return [(b, ds, want[b]) for b, ds in here.items()]


def spread(category, recs, emb_n, order, budget, sounds=None) -> bool:
    """Marks the records a category should take, d["even"] their order, where there are more than it
    has places for (budget), and says whether it did. order: a fixed draw of a record. sounds: the
    records to spread them over, else the same ones. Ones you rated 3 and the previous build's come
    first, then the surest (d["tier"], listen.py), each spread evenly."""
    sure = [d for d in recs if not d.get("unusual") and not d.get("clip")]
    if len(sure) <= budget:
        return False
    aside = float(UNUSUAL_SHARE.get(category, 0.0))
    kits = float(KIT_ACOUSTIC_SHARE.get(category, 0.0))
    alike = CATEGORIES.get(category, {}).get("near_dup_cos", NEAR_DUP_COS)
    from ..sets import KIT_ACOUSTIC_PACKS

    def kit(d):
        return bool(KIT_ACOUSTIC_PACKS.search(_pack_key2(d["path"])))

    def holds(d):                       # (one that only fills holds no place)
        return _stays(d) and not d.get("last")

    def rank(d):
        return _rating_rank(d), d.get("tier") or 0
    with _limit_threads():
        for band, ds, want in _bands(category, [d for d in recs if not d.get("clip")], budget):
            known = len({d.get("vendor") for d in ds} - {None})
            s = _Spread(emb_n, order, int(VENDOR_MAX_SHARE * want) if known >= VENDORS_MIN else None,
                        max(0, int(SHAKEN_SHARE * want) - sum(bool(d.get("shaken")) and _own(d) for d in ds)), float(NEAR_COPY_COS.get(category) or 0.0))
            plain, odd = [d for d in ds if not d.get("unusual")], [d for d in ds if d.get("unusual")]
            near = [d for d in sounds or () if band is None or d.get("band") == band] or plain
            s.sounds(near)
            for d in sorted((d for d in plain if d.get("pin")), key=order):
                s.add(d)
            stay = [d for d in ds if not d.get("pin") and holds(d)]
            # (an unusual one the last build took holds one of their places)
            room = max(0, int(round(aside * want)) - sum(bool(d.get("unusual")) for d in stay))
            # (the ones that hold their places aren't counted against a vendor: a rebuild keeps them all)
            # (nor do they fill the places the acoustic kits are owed, except the ones you rated 3
            # or like and the kits' own: a kit that gave its place to another would do so at every build)
            owed = max(0, int(round(kits * want)) - sum(kit(d) for d in s.picks + stay)) if kits else 0
            owed = min(owed, sum(kit(d) for d in plain if not d.get("pin") and not holds(d)))
            # (then what you'd rate 4 or 3 or agreed to keep, before the others: they are what a category over its budget gives up)
            for first in (lambda d: not _rating_rank(d), lambda d: _held(d) or _tie(d) < 0, lambda d: owed and kit(d)):
                held = {id(d) for d in s.picks}
                s.take([d for d in stay if first(d) and id(d) not in held], want - len(s.picks), capped=False)
            held = {id(d) for d in s.picks}
            s.take([d for d in stay if id(d) not in held], want - owed - len(s.picks), capped=False)
            rest = [d for d in plain if not d.get("pin") and not holds(d)]
            phases = sorted({rank(d) for d in rest})
            if owed:
                live, goal = [d for d in rest if kit(d)], min(len(s.picks) + owed, want)
                for phase in phases:
                    s.take([d for d in live if rank(d) == phase], goal - len(s.picks), apart=alike, new=True)
                have = {id(d) for d in s.picks}
                rest = [d for d in rest if id(d) not in have]
                # (what they couldn't fill, their vendor at its share, goes back to the last build's picks)
                s.take([d for d in stay if id(d) not in have], goal - len(s.picks), capped=False)
            for phase in phases:
                s.take([d for d in rest if rank(d) == phase], want - min(room, len(odd)) - len(s.picks), new=True)
            odd = [d for d in odd if not holds(d)]
            if odd and room:
                s.sounds(odd)
                s.take(odd, min(room, want - len(s.picks)), new=True)
                s.sounds(near)
            # what a later step leaves out is made up from these: the previous build's others first
            spare = int(want * (1 + SPARE))
            have = {id(d) for d in s.picks}
            s.take([d for d in stay if id(d) not in have], spare - len(s.picks), capped=False)
            for phase in phases:
                s.take([d for d in rest if id(d) not in have and rank(d) == phase], spare - len(s.picks), new=True)
            for i, d in enumerate(s.picks):
                d["even"] = i
            # (listen.py leaves an unmarked shaker or unsure hit out anyway: it mustn't take its copy along)
            s.one_each(sorted((d for d in ds if d.get("even") is None and not holds(d) and not _own(d)
                               and not d.get("unusual") and not d.get("shaken")), key=lambda d: (rank(d), _tie(d), order(d))))
    return True


def places(rec, groups, bands, category, budget, floor, ceil, room):
    """Each folder's places when its category's picks were spread (spread()), a budget's worth of the first
    ones: a full folder's go to the next ones elsewhere, and none is under the floor its files allow.
    None when they weren't spread."""
    marked = [(rec[i]["even"], i, j) for j, g in enumerate(groups) for i in g if rec[i].get("even") is not None]
    if not marked:
        return None
    marked.sort()
    shares = CATEGORIES.get(category, {}).get("band_share") or {None: 1.0}
    keyed = shares != {None: 1.0}
    whole = sum(shares.get(k, 0.0) for k in set(bands)) if keyed else 1.0
    most = [min(ceil, r) for r in room]
    n, used = [0] * len(groups), set()

    def give(want, band=None):
        for _rank, i, j in marked:
            if want <= 0:
                return
            if i not in used and n[j] < most[j] and (band is None or bands[j] == band):
                n[j] += 1
                used.add(i)
                want -= 1
    for k in sorted(set(bands), key=str) if keyed else [None]:
        want = int(round(budget * (shares.get(k, 0.0) / (whole or 1.0)))) if keyed else budget
        give(want, k)
        js = [j for j in range(len(n)) if not keyed or bands[j] == k]
        for j, x in zip(js, _fill(want, [most[j] for j in js], [room[j] for j in js], [n[j] for j in js])):
            n[j] = x
    give(budget - sum(n))               # what a band couldn't hold goes to the others
    n = _fill(budget, most, room, n)
    least = [min(floor, m) for m in most]
    n = [max(a, b) for a, b in zip(n, least)]
    while sum(n) > budget and n != least:
        n[max((j for j in range(len(n)) if n[j] > least[j]), key=lambda j: (n[j], -j))] -= 1
    return n

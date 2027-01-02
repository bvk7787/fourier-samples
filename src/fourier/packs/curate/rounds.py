"""An improvement round: `fourier trial NAME --round` swaps the picks that add least for the sounds that add most.

Picks stay put (settle.py), so a better sound seldom gets in by itself. A round measures how well a category's picks cover
the sounds it's for (its candidates, and for a drum every hit the ear gives it): how near each is to its nearest pick, by CLAP.
It brings in the candidate that brings them nearest in all, takes out the pick of its band that is missed least, and measures
again, until it has changed the share you asked for or no swap is worth it (LINE). The vendor cap's own choice among a big
vendor's files doesn't bind it, only the share: one may come in for another of that vendor's.

What you rated 4 or 3, moved or hold never leaves. What you rated 2 counts for nothing, so it leaves first. Your taste counts in
drum loops only, where the guess at it is proven (taste.py), and there a loop never takes the place of one you'd like better.
"""
from __future__ import annotations

import os
from collections import Counter

import numpy as np

from .. import why_log
from ..curate_config import CATEGORIES, VENDOR_MAX_SHARE
from ..limits import ROUND_MOST
from .even import FOLDER_SEEN, VENDORS_MIN
from .notes import _held, _retune_conflicts, _tie
from .settle import _elsewhere, _lost_later, _repeats, tempo_fits
from .sticky import _previous, _previous_folders, _round_share

# A swap is worth it when it adds more than half of what the category's middle pick adds. Over ten simulated rounds that made a
# fifth fewer swaps than taking every gain and covered as much, and 9% of them, not 22%, threw out what an earlier round had
# brought in. At a whole middle pick it covered less.
LINE = 0.5


class _Cover:
    """How near each sound of the pool is to its nearest pick, and what a swap does to that. Seats are the picks, by number: a
    swap gives a newcomer the other's seat. worth: what each sound counts for, as a newcomer or as a pick."""

    def __init__(self, X, counts, seats, new, worth):
        self.X, self.counts, self.seats, self.new, self.worth = X, counts, seats, new, worth
        self.to_pick, self.to_new, self.rows = X @ X[seats].T, X @ X[new].T, np.arange(len(X))
        self._measure()
        self.adds = self._nearer(self.rows, self.best)
        self.typical = float(np.median(self._missed(self.then)))

    def _measure(self):
        """Each sound's nearest pick, how near it is, and how near the next one is."""
        self.first = self.to_pick.argmax(1)
        self.best = self.to_pick[self.rows, self.first]
        self.to_pick[self.rows, self.first] = -1
        self.then = self.to_pick.max(1)
        self.to_pick[self.rows, self.first] = self.best

    def _nearer(self, rows, best):
        return (np.maximum(self.to_new[rows] - best[rows, None], 0) * self.counts[rows, None]).sum(0)

    def _missed(self, then):
        return (np.bincount(self.first, np.maximum(self.best - then, 0) * self.counts, len(self.seats)) * self.worth[self.seats]).round(6)

    def gains(self):
        """What each newcomer would add."""
        return (self.adds * self.worth[self.new]).round(6)

    def missed(self, q):
        """What would be missed of each pick, with newcomer q in."""
        return self._missed(np.maximum(self.then, self.to_new[:, q]))

    def nearest_to(self, q, k) -> tuple[int, int]:
        """How many sounds newcomer q would be the nearest pick to, and how many seat k's pick is now."""
        return int((self.to_new[:, q] > self.best).sum()), int((self.first == k).sum())

    def swap(self, q, k):
        self.to_pick[:, k], self.seats[k], was = self.to_new[:, q], self.new[q], self.best
        self._measure()
        moved = self.rows[was != self.best]         # (only the sounds around the two have another nearest pick)
        self.adds += self._nearer(moved, self.best) - self._nearer(moved, was)


def improve(b) -> None:
    """Makes the round's swaps among a category's picks (b.clusters), each with its reason in b.why["round"]:
    {the one that left: [what each of the two adds, the one that came]}."""
    if not _round_share() or not b.prev_srcs:
        return
    rec, at, home = b.rec, {i: c for c in b.clusters for i in c["_pick"]}, {i: c for c in b.clusters for i in c["idxs"]}
    home.update(dict.fromkeys(range(len(rec), len(rec) + len(b.spare))))         # (no folder yet: the one of the pick most like it)
    rec.extend(b.spare)
    answered = len(b.prev_srcs) - sum(bool(rec[i].get("incumbent")) for i in at)
    room = min(len(b.prev_srcs) * _round_share() // 100, len(b.prev_srcs) * ROUND_MOST // 100 - answered)
    left_out = {s for reason, got in b.why.items() if reason not in (why_log.ADMITTED, "vendor_capped") for s in got}
    some = [i for i in home if i not in at and rec[i]["id"] not in left_out and not rec[i].get("unsure") and not _kit(rec[i]) and not _disliked(rec[i])]
    taken = _taken_notes(b, [rec[i] for i in some])
    new = np.array(sorted(i for i in some if rec[i]["path"] not in taken), dtype=int)
    if room <= 0 or not len(new):
        return
    near = Counter(os.path.dirname(r["path"]) for r in rec)
    cover = _Cover(b.emb_n[[r["row"] for r in rec]], np.array([min(1.0, FOLDER_SEEN / near[os.path.dirname(r["path"])]) for r in rec]),
                   np.array(sorted(at)), new,
                   np.array([0.0 if _disliked(r) else 1.0 if _liked(r) or not b.taste else r["chance"] for r in rec]))
    was = _previous_folders(b.category)
    folder = {i: was.get(rec[i]["path"], ("",))[0] for i in at if rec[i].get("incumbent") and not _liked(rec[i]) and not _kit(rec[i])}
    size = Counter(was.get(rec[i]["path"], ("",))[0] for i in at)
    passed, elsewhere, why = set(), _elsewhere(b), b.why.setdefault("round", {})
    while len(why) < room and (found := _next(b, cover, at, folder, size, passed, elsewhere)):
        q, k = found
        i, j = int(new[q]), int(cover.seats[k])
        mine, its = cover.nearest_to(q, k)
        why[rec[j]["id"]] = [f"the nearest pick to {mine:,} of your sounds, where the one leaving was to {its:,}"
                             + (f"; {cover.worth[i]:.0%} likely to be liked, against {cover.worth[j]:.0%}" if b.taste else ""), rec[i]["id"]]
        cover.swap(q, k)
        at.pop(j)["_pick"].remove(j)
        at[i] = home[i] or at[max((x for x in at if rec[x].get("band") == rec[i].get("band")), key=lambda x: cover.X[x] @ cover.X[i])]
        at[i]["_pick"].append(i)
        b.why.get("vendor_capped", {}).pop(rec[i]["id"], None)
        size[folder.pop(j)] -= 1
        passed.add(i)
    b.log(f"{b.category}: {len(why)} swapped in the improvement round")


def _next(b, cover, at, folder, size, passed, elsewhere):
    """The most useful swap left, as (newcomer, seat), or None when none is worth it. folder: {a pick that may leave: its folder};
    size: {folder: its picks}; passed: newcomers that are in, or that a later step would drop."""
    rec, worth, gains = b.rec, cover.worth, cover.gains()
    least = LINE * cover.typical
    capped = not b.cfg.get("no_vendor_cap") and len({rec[i].get("vendor") for i in at}) >= VENDORS_MIN
    for q in np.argsort(-gains, kind="stable"):
        if gains[q] <= least:
            return None
        i = int(cover.new[q])
        if i in passed:
            continue
        bpm = rec[i].get("bpm_fold") or rec[i].get("bpm")
        fits = {f for f, n in size.items() if n > b.floor and tempo_fits(f, bpm)}
        vendor = rec[i].get("vendor")
        full = capped and vendor and sum(rec[j].get("vendor") == vendor for j in at) >= VENDOR_MAX_SHARE * len(at)
        seats = [k for k, j in enumerate(cover.seats) if folder.get(j) in fits and rec[j].get("band") == rec[i].get("band") and worth[j] <= worth[i]
                 and (not full or rec[j].get("vendor") == vendor)]
        if not seats:
            continue
        missed = cover.missed(q)
        k = min(seats, key=lambda k: (missed[k], rec[cover.seats[k]]["path"]))
        if gains[q] - missed[k] <= least:
            continue
        # (a later step would drop it: it repeats a pick, plays its set's note on a C that's taken, or _lost_later)
        if _repeats(b, [i], at)[i] or i in {x for pair in _retune_conflicts([[*at, i]], rec, b.nroots).items() for x in pair} \
                or _lost_later(b, [i], elsewhere):
            passed.add(i)
            continue
        return q, k
    return None


def _taken_notes(b, some) -> set:
    """The files among these that would play a C another category's pick of their set plays already: that pick stays."""
    from .parallel import _cross_one_note
    mine = [dict(src=r["path"], retune=r.get("retune"), root_src=r.get("root_src"), root_midi=r.get("root_midi")) for r in some]
    lost = _cross_one_note([(b.category, None, mine), *((c, None, _previous(c).get("entries")) for c in CATEGORIES if c != b.category)])
    return {src for src, (category, *_note) in lost.get(b.category, {}).items() if category != b.category}


def _disliked(r) -> bool:
    return _tie(r) > 0 or r.get("level") == "fine"


def _liked(r) -> bool:
    return bool(r.get("pin")) or _held(r) or _tie(r) < 0 or r.get("level") == "good"


def _kit(r) -> bool:
    """A file of an MPC program kit, which is in the master whether it has a seat or not (category._seat_kit_files)."""
    return bool(r.get("program") or r.get("kit_take"))

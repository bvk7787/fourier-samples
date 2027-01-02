"""An improvement round: `fourier trial NAME --round` swaps the picks that add least for the sounds that add most.

Picks stay put (settle.py), so a better sound seldom gets in by itself. A round measures how near each sound a category is
for is to its nearest pick. In comes the candidate that brings them nearest in all, out goes the pick of its band that is
missed least, and it measures again, until it has changed the share you asked for or no swap is worth it (LINE).
docs/curation.md has the rules.
"""
from __future__ import annotations

import json
import os
import shutil
from collections import Counter
from pathlib import Path

import numpy as np

from .. import why_log
from ...digest import md5_file
from ..curate_config import CATEGORIES, VENDOR_MAX_SHARE
from ..limits import ROUND_MOST
from .even import FOLDER_SEEN, VENDORS_MIN
from .notes import _held, _retune_conflicts, _tie
from .settle import _elsewhere, _lost_later, _repeats, tempo_fits
from .sticky import _in_kits, _previous, _previous_folders, _previous_sources, _round_share, _sample_ids

# A swap is worth it when it adds more than half of what the category's middle pick does. In ten simulated rounds, next to taking
# every gain, that covered as much with a fifth fewer swaps, and fewer of them undid an earlier round's.
LINE = 0.5
CLOSE = 0.85            # two sounds this alike (CLAP) are "much like" each other, in a swap's reason


class _Cover:
    """How near each sound of the pool is to its nearest pick, and what a swap does to that. Seats are the picks, by number: a
    swap gives a newcomer the other's seat. worth: what each sound counts for, as a newcomer or as a pick."""

    def __init__(self, X, counts, seats, new, worth):
        self.X, self.counts, self.seats, self.new, self.worth = X, counts, seats, new, worth
        self.to_pick, self.to_new, self.rows = X @ X[seats].T, X @ X[new].T, np.arange(len(X))
        self._measure()
        self.was, self.had = self.best, self.seats[self.first]         # (each sound's nearest pick before the round)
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

    def swap(self, q, k):
        self.to_pick[:, k], self.seats[k], was = self.to_new[:, q], self.new[q], self.best
        self._measure()
        moved = self.rows[was != self.best]         # (only the sounds around the two have another nearest pick)
        self.adds += self._nearer(moved, self.best) - self._nearer(moved, was)


def improve(b) -> None:
    """Makes the round's swaps among a category's picks (b.clusters), each with its reason in b.why["round"]:
    {the one that left: [the reason (_reason), the one that came]}."""
    if not _round_share() or not b.prev_srcs:
        return
    rec, at, home = b.rec, {i: c for c in b.clusters for i in c["_pick"]}, {i: c for c in b.clusters for i in c["idxs"]}
    home.update(dict.fromkeys(range(len(rec), len(rec) + len(b.spare))))         # (no folder yet: the one of the pick most like it)
    rec.extend(b.spare)
    answered = len(b.prev_srcs) - sum(bool(rec[i].get("incumbent")) for i in at)
    # (one in a hundred is left for what a later step drops, or a round up to the ceiling could be refused for it)
    had = len(b.prev_srcs)
    room = min(had * _round_share() // 100, had * ROUND_MOST // 100 - max(1, had // 100) - answered)
    left_out = {s for reason, got in b.why.items() if reason not in (why_log.ADMITTED, "vendor_capped") for s in got}
    some = [i for i in home if i not in at and rec[i]["id"] not in left_out and rec[i].get("spare", True) and not _kit(rec[i]) and not _disliked(rec[i])]
    taken = _taken_notes(b, [rec[i] for i in some])
    new = np.array(sorted(i for i in some if rec[i]["path"] not in taken), dtype=int)
    if room <= 0 or not len(new):
        return
    near = Counter(os.path.dirname(r["path"]) for r in rec)
    cover = _Cover(b.emb_n[[r["row"] for r in rec]], np.array([min(1.0, FOLDER_SEEN / near[os.path.dirname(r["path"])]) for r in rec]),
                   np.array(sorted(at)), new,
                   np.array([0.0 if _disliked(r) else 1.0 if _liked(r) or not b.taste else r.get("chance", 0.0) for r in rec]))
    was = _previous_folders(b.category)
    kits = _in_kits()                           # (a kit made from the picks can need every hit it has)
    folder = {i: was.get(rec[i]["path"], ("",))[0] for i in at
              if rec[i].get("incumbent") and not _liked(rec[i]) and not _kit(rec[i]) and (rec[i]["path"] not in kits or _disliked(rec[i]))}
    size = Counter(was.get(rec[i]["path"], ("",))[0] for i in at)
    passed, elsewhere, swaps = set(), _elsewhere(b), []
    while len(swaps) < room and (found := _next(b, cover, at, {j for _i, j in swaps}, folder, size, passed, elsewhere)):
        q, k = found
        i, j = int(new[q]), int(cover.seats[k])
        cover.swap(q, k)
        at.pop(j)["_pick"].remove(j)
        at[i] = home[i] or at[max((x for x in at if rec[x].get("band") == rec[i].get("band")), key=lambda x: cover.X[x] @ cover.X[i])]
        at[i]["_pick"].append(i)
        b.why.get("vendor_capped", {}).pop(rec[i]["id"], None)
        size[folder.pop(j)] -= 1
        passed.add(i)
        swaps.append((i, j))
    b.why["round"] = {rec[j]["id"]: [_reason(b, cover, i, j), rec[i]["id"]] for i, j in swaps}
    b.log(f"{b.category}: {len(swaps)} swapped in the improvement round")


def _next(b, cover, at, left, folder, size, passed, elsewhere):
    """The most useful swap left, as (newcomer, seat), or None when none is worth it. left: what the round took out;
    folder: {a pick that may leave: its folder}; size: {folder: its picks}; passed: newcomers that are in, or that a later step would drop."""
    rec, worth, gains = b.rec, cover.worth, cover.gains()
    least = LINE * cover.typical
    capped = len({rec[i].get("vendor") for i in at}) >= VENDORS_MIN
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
        # (a later step would drop it: it repeats a pick, plays its set's note on a C that's taken, or _lost_later. One that left
        # counts as a pick, since give_back may bring it back)
        if _repeats(b, [i], {*at, *left})[i] or i in {x for pair in _retune_conflicts([[*at, *left, i]], rec, b.nroots).items() for x in pair} \
                or _lost_later(b, [i], elsewhere):
            passed.add(i)
            continue
        return q, k
    return None


def give_back(out_dir, results) -> None:
    """Undoes each swap whose newcomer a step after the picks dropped (two categories can bring in one recording in the same round):
    the pick that left comes back with its file and entry from the last master, so no place ends empty. results: [(category, summary, entries)]."""
    if not _round_share():
        return
    last = str(out_dir).removesuffix(".next")
    for category, summary, entries in results:
        doc = why_log.read(out_dir, category) or {}
        swaps = (doc.get("out") or {}).get("round") or {}
        here = set(_sample_ids([e["src"] for e in entries or ()]).values()) if swaps else set()
        lost = {sid for sid, (_said, new) in swaps.items() if new not in here}
        if not lost:
            continue
        now, prev = _previous_sources(category), doc.get("prev") or {}
        shelf = Path(out_dir) / category
        folders = json.loads((shelf / "_manifest.json").read_text())
        for e in _previous(category).get("entries", ()):
            old, new, sid = Path(last) / category / e["out"], shelf / e["out"], str(prev.get(e["src"]))
            home = next((f for f in folders if f.get("family") == e["family"]), None)
            if sid not in lost or home is None or new.exists() or not old.is_file() or md5_file(old) != e["out_md5"]:
                continue
            shutil.copy2(old, new)
            entries.append({**e, "src": now.get(e["src"], e["src"])})
            home["copied"] = home.get("copied", 0) + 1
            del swaps[sid]
            doc["counts"]["round"] = len(swaps)
        summary["files"] = len(entries)
        (shelf / "_manifest.json").write_text(json.dumps(folders, indent=2))
        why_log.write(out_dir, category, doc)


def _reason(b, cover, i, j) -> str:
    """What bringing in i for j did for the category, the whole round done: the sounds that had no pick much like them (CLOSE) and
    have one in i, and what still covers for j."""
    rec, near, sounds = b.rec, cover.seats[cover.first], np.arange(len(cover.X))
    gained = (cover.was < CLOSE) & (cover.best >= CLOSE) & (near == i) & (sounds != i)
    nearer = (cover.best > cover.was) & (near == i) & (sounds != i)
    lost = (cover.was >= CLOSE) & (cover.best < CLOSE) & (cover.had == j) & (sounds != j)
    n, more, less = int(gained.sum()), int(nearer.sum()), int(lost.sum())
    if n:
        said = f"{_sounds(n)} in your library had no pick much like {'it' if n == 1 else 'them'}, and now {'does' if n == 1 else 'do'}"
    elif cover.was[i] < CLOSE:
        said = "no pick was much like the newcomer"
    elif more:
        said = f"no sound gets its first pick much like it, but {_sounds(more)} {'has' if more == 1 else 'have'} one more like {'it' if more == 1 else 'them'} than before"
    else:
        said = "the only sound the newcomer covers better than before is itself"
    alike = cover.X[cover.seats] @ cover.X[j]
    k = int(cover.seats[alike.argmax()])
    name = f"{os.path.splitext(os.path.basename(rec[k]['path']))[0]}, which {'stays' if rec[k].get('incumbent') else 'comes in'}"
    said += f". The one leaving is much like {name}" if alike.max() >= CLOSE else f". No pick is much like the one leaving; the nearest is {name}"
    if less:
        said += f", and {_sounds(less)} {'has' if less == 1 else 'have'} no pick much like {'it' if less == 1 else 'them'} any more"
    if b.taste:
        said += f". How you'd like them: the newcomer {_chance(rec[i])}, the one leaving {_chance(rec[j])}"
    return said


def _sounds(n) -> str:
    return f"{n:,} sound" + ("" if n == 1 else "s")


def _chance(r) -> str:
    return "rated 3 or 4" if _liked(r) else "rated 2 or 1" if _disliked(r) else f"{r.get('chance', 0.0):.0%} likely"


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

"""Families: how a category's pool becomes folders.

Clustering (_cluster, _cluster_by_tempo), folder counts and the budget's allocation
(_allocate_budget, _allocate_banded), medoid and spread picks (_spread_keep, _stable_pick),
sibling caps (_cap_siblings), folder merges and splits, and the evidence a family name's
genre and instrument words need.
"""
from __future__ import annotations

import os
import re
from collections import Counter, defaultdict
from contextlib import nullcontext

import numpy as np

from ..curate_config import (
    PHRASE_INSTRUMENTS, FOLDER_TARGET_FILES, FOLDER_MIN, NAME_TOPK, GENRE_WORDS, INSTRUMENT_WORDS, INSTRUMENT_NAMED,
    INSTRUMENT_NAMED_MIN, INSTRUMENT_NAMED_WORDS, GENRE_SUPPORT_MIN,
    SIBLING_CAP, FOLDER_MIN_FILES, CURATION_SEED, TEMPO_BAND_MIN, LOOP_STYLES)
from .. import identity as _id   # what counts as the same sound (four tiers)

from .notes import _held, _name_root_midi, _rating_rank, _stays, _tie


MERGE_COS = 0.80
NAME_SHARE = 0.40
# Budget model: a category's file BUDGET (curate_config.BUDGETS) is distributed
# across its families proportional to cluster size, each folder clamped to
# [MIN_PER_FAMILY, MAX_PER_FAMILY]. So fewer families => fuller folders and the
# category total tracks the budget regardless of how the clustering shook out.
MIN_PER_FAMILY = 6
# MAX_PER_FAMILY (120, limits.py), with FOLDER_MAX: few, full folders
# A category gets at least ceil(FAMILY_HEADROOM x budget / ceiling) families (up to its
# kmax). With fewer, every folder sits at the ceiling and cluster size stops mattering:
# a small family and one many times its size would get the same number of kicks. More,
# smaller families keep folders browsable on the hardware and let the budget follow cluster size.
FAMILY_HEADROOM = 1.5


def _family_kmin(budget, ceil, kmin, kmax, n=None, floor=MIN_PER_FAMILY,
                 headroom=FAMILY_HEADROOM):
    """The minimum cluster count for a category (see FAMILY_HEADROOM). The extra
    families are only asked for while each could still fill its floor (n // floor)."""
    need = int(np.ceil(headroom * budget / max(ceil, 1)))
    if n is not None:
        need = min(need, n // max(floor, 1))
    return int(min(kmax, max(kmin, need)))

# --- Selection / export tuning (deterministic; per-category overridable via cfg) ---
QUAL_WEIGHT = 0.06        # medoid nudge toward higher measured quality (breaks near-ties)
FAVOR_WEIGHT = 0.10       # medoid nudge toward favored sources (curate_config.FAVORED_SOURCES)
NEAR_DUP_COS = 0.985      # CLAP cosine above which two samples are treated as near-identical
LEAN_WEIGHT = 0.10        # medoid nudge by a rating that only teaches (ratings.leans): it settles near-ties
CHANCE_WEIGHT = 0.30      # medoid nudge toward the files you'd likely rate 3 or 4 (curate/taste.py)
SHORTLIST = 1.5           # with chances, a folder picks among this many of its likeliest unrated files a place
STAY_ON_LIST = 2.0        # ...and the previous build's keep their places while they're among this many, if you've rated since
SAME_CHANCE = 0.02        # a chance this close to the last one on the list is as good


def _limit_threads():
    """Pin BLAS/OpenMP to one thread so KMeans and PCA are reproducible on-machine
    (their multi-threaded float reductions are otherwise run-to-run nondeterministic
    even with a fixed random_state)."""
    try:
        from threadpoolctl import threadpool_limits
        return threadpool_limits(limits=1)
    except Exception:
        return nullcontext()


def _allocate_budget(sizes, budget, floor, ceil):
    """Distribute a category's file `budget` across families of the given cluster
    `sizes`, proportional to size and clamped to [floor, min(ceil, size)]. Returns a
    per-family count. If too few families to spend the budget (all hit the ceiling),
    the total lands under budget rather than padding folders with near-dupes."""
    k = len(sizes)
    if k == 0:
        return []
    tot = sum(sizes) or 1
    hi = [min(ceil, s) for s in sizes]
    lo = [min(floor, s) for s in sizes]
    alloc = [int(min(hi[i], max(lo[i], round(budget * sizes[i] / tot)))) for i in range(k)]
    guard = 0
    while sum(alloc) < budget and guard < 100000:
        cand = [i for i in range(k) if alloc[i] < hi[i]]
        if not cand:
            break
        i = max(cand, key=lambda i: (sizes[i] - alloc[i], sizes[i], -i))
        alloc[i] += 1
        guard += 1
    while sum(alloc) > budget and guard < 200000:
        cand = [i for i in range(k) if alloc[i] > lo[i]]
        if not cand:
            break
        i = max(cand, key=lambda i: (alloc[i], sizes[i], -i))
        alloc[i] -= 1
        guard += 1
    return alloc


def _fill(want, most, weights, start):
    """`start` topped up to `want` in all, a file at a time to the one with the most weight a file
    (never past `most`)."""
    n = list(start)
    while sum(n) < want:
        open_ = [i for i in range(len(n)) if n[i] < most[i]]
        if not open_:
            break
        n[max(open_, key=lambda i: (weights[i] / (n[i] + 1), -i))] += 1
    return n


def _share_ranges(can, weights, least, whole, budget):
    """Files a tempo range when room follows your ratings (curate/taste.py): the budget by weight,
    never past what a range can give nor under its least. The ones kept `whole` come first."""
    out = {z: can[z] for z in can if z in whole}
    keys = sorted((z for z in can if z not in whole), key=str)
    got = _fill(budget - sum(out.values()), [can[z] for z in keys], [round(weights[z], 4) for z in keys],
                [min(least[z], can[z]) for z in keys])
    return {**out, **dict(zip(keys, got))}


def _divide_range(want, room, held, keeps, floor, ceil, mine=None):
    """A range's `want` files among its folders: as the previous build held them when that adds up,
    else from there, each folder at least `floor` and its Keeps, the rest by size. mine: how many each
    holds that you rated 4 or 3: the last places to go."""
    most = [min(ceil, r) for r in room]
    n = [min(m, h) for m, h in zip(most, held)]
    if sum(n) == want:
        return n
    least = [min(max(floor, k), m) for k, m in zip(keeps, most)]
    soft = [min(max(a, b), m) for a, b, m in zip(least, mine or least, most)]
    n = [max(a, b) for a, b in zip(n, soft)]
    for low in (soft, least):
        while sum(n) > want and n != low:
            n[max((q for q in range(len(n)) if n[q] > low[q]), key=lambda q: (n[q], -q))] -= 1
    return _fill(want, most, room, n)


def _hand_on(n, want, most, held, weights):
    """The places a range's folders can't hold (a folder takes `ceil` files at most) go to folders with
    room anywhere: first back to the ones the previous build gave them to, then by weight."""
    n = list(n)
    for j in sorted(range(len(n)), key=lambda j: (n[j] - min(held[j], most[j]), j)):
        n[j] += max(0, min(want - sum(n), min(held[j], most[j]) - n[j]))
    return _fill(want, most, weights, n)


def _allocate_banded(sizes, keys, shares, budget, floor, ceil, prefer=None):
    """_allocate_budget per band: each band gets its fixed share of the budget (shares
    renormalized over the bands present), spread over its families by size. What a band
    can't hold (its pool is small) goes to families with room anywhere: first to families
    under `prefer` (the previous build's files in them), then largest gap first. Without
    `prefer` a one-file change in a pool's size tipped a near-tie between two bands, and
    ACOUSTIC swapped a file every build."""
    present = sorted({k for k in keys}, key=str)
    tot = sum(shares.get(k, 0.0) for k in present) or 1.0
    alloc = [0] * len(sizes)
    for k in present:
        idx = [i for i, kk in enumerate(keys) if kk == k]
        sub = _allocate_budget([sizes[i] for i in idx], int(round(budget * shares.get(k, 0.0) / tot)),
                               floor, ceil)
        for i, a in zip(idx, sub):
            alloc[i] = a
    hi = [min(ceil, s) for s in sizes]
    guard = 0
    while sum(alloc) < budget and guard < 100000:
        cand = [i for i in range(len(sizes)) if alloc[i] < hi[i]]
        if not cand:
            break
        i = max(cand, key=lambda i: (bool(prefer) and alloc[i] < prefer[i], sizes[i] - alloc[i], sizes[i], -i))
        alloc[i] += 1
        guard += 1
    lo = [min(floor, s) for s in sizes]
    while sum(alloc) > budget and guard < 200000:
        cand = [i for i in range(len(sizes)) if alloc[i] > lo[i]]
        if not cand:
            break
        i = max(cand, key=lambda i: (bool(prefer) and alloc[i] > prefer[i], alloc[i], sizes[i], -i))
        alloc[i] -= 1
        guard += 1
    return alloc


def _instrument_label(pack):
    """A folder label for an instrument pack: the first instrument word its name holds
    (the pianos, then a library overlay's own pack words, INSTRUMENT_LABELS_EXTRA, then the
    orchestral sections), else the pack name."""
    from ..curate_config import INSTRUMENT_LABELS_EXTRA
    p = pack.lower()
    for key, lab in (("grand piano", "grand-piano"), ("upright piano", "upright-piano"),
                     *(tuple(x) for x in INSTRUMENT_LABELS_EXTRA),
                     ("woodwind", "woodwinds"), ("string", "strings"), ("brass", "brass"),
                     ("mallet", "mallets")):
        if key in p:
            return lab
    return re.sub(r"[^a-z0-9]+", "-", p).strip("-")


_GENRE_RX = {w: (re.compile(r"(?<![a-z0-9])" + re.escape(w) + r"(?![a-z0-9])", re.I), re.compile(p, re.I))
             for w, p in GENRE_WORDS.items()}


def _word_rx(words) -> dict:
    return {w: (re.compile(r"(?<![a-z0-9])" + re.escape(w) + r"(?![a-z0-9])", re.I), re.compile(p, re.I)) for w, p in words.items()}


_INST_RX = _word_rx(INSTRUMENT_WORDS)
_NAMED_RX = {**_word_rx(INSTRUMENT_NAMED_WORDS), **_INST_RX}


def _inst_backers(phrase, category=None, band=None):
    """For each instrument / source noun in a naming phrase or a folder name (INSTRUMENT_WORDS, and
    INSTRUMENT_NAMED_WORDS in a category that names its folders for instruments), the pattern
    a file's path or Ableton tags must match to back it ("djembe hit" -> [djembe]). band: the folder's,
    whose word leads the name whatever it holds."""
    words = _NAMED_RX if category in INSTRUMENT_NAMED else _INST_RX
    return [rx for w, (word_rx, rx) in words.items() if w != band and word_rx.search(phrase)]


def _backed(phrase, texts, category=None, band=None) -> bool:
    """Whether enough of a folder's files (texts: their paths and tags) back every instrument a phrase or
    name states: GENRE_SUPPORT_MIN of them, or half in a category that names its folders for instruments."""
    least = INSTRUMENT_NAMED_MIN if category in INSTRUMENT_NAMED else GENRE_SUPPORT_MIN
    return all(np.mean([bool(rx.search(t)) for t in texts]) >= least for rx in _inst_backers(phrase, category, band))


def genre_evidence(category, rel, bpm=None, band=None):
    """What backs a folder's genre words for one file: its path, plus JUNGLE_TEMPO_TOKEN for
    a DRUMLOOPS break (not tops) at JUNGLE_BPM, which backs "jungle" only."""
    from ..curate_config import JUNGLE_BPM, JUNGLE_TEMPO_TOKEN
    if category == "DRUMLOOPS" and band not in ("tops", *LOOP_STYLES) and bpm and JUNGLE_BPM[0] <= bpm <= JUNGLE_BPM[1]:
        return f"{rel} {JUNGLE_TEMPO_TOKEN}"
    return rel


def _genre_backers(phrase):
    """For each genre / drum-machine word in a naming phrase, the path pattern that must
    back it ("909 house kick" -> [909, house])."""
    return [path_rx for w, (word_rx, path_rx) in _GENRE_RX.items() if word_rx.search(phrase)]


def _phrase_support(V, T, allowed, topk=NAME_TOPK):
    """Share of files (rows of V) for which each allowed phrase (columns of T) is among
    their own top-k phrases. Returns {column: share}."""
    cols = np.where(allowed)[0]
    if not len(cols) or not len(V):
        return {}
    S = V @ T[cols].T
    k = min(topk, len(cols))
    top = np.argsort(-S, axis=1)[:, :k]
    share = np.bincount(top.ravel(), minlength=len(cols)) / len(V)
    return {int(q): float(share[j]) for j, q in enumerate(cols)}


def _folder_kmax(kmax, budget, n):
    """A small category gets about one folder per FOLDER_TARGET_FILES files (at least
    FOLDER_MIN); never more folders than kmax."""
    return min(kmax, max(FOLDER_MIN, int(round(min(budget, n) / FOLDER_TARGET_FILES))))


_VEL_WORDS = {"ppp": 1, "pp": 2, "p": 3, "mp": 4, "mf": 5, "f": 6, "ff": 7, "fff": 8,
              "soft": 2, "quiet": 2, "med": 5, "medium": 5, "hard": 7, "loud": 7}


def _velocity_rank(path):
    """How hard a multisample layer was played, from its name ("_v3_", "_ff_", "Soft"):
    higher is louder; None when the name doesn't say."""
    stem = os.path.splitext(os.path.basename(path or ""))[0].lower()
    for t in re.split(r"[\s_\-]+", stem):
        m = re.fullmatch(r"v(\d{1,2})", t)
        if m:
            return int(m.group(1))
        if t in _VEL_WORDS:
            return _VEL_WORDS[t]
    return None


def _prefer_loud_layers(rest, rec, room):
    """For a set whose names carry velocity layers, the loudest layer of each note first
    (a soft pizzicato or ppp hit is dull and quiet once exported): one per note spread
    by pitch, then the next-loudest layers if room is left. Sets without velocity words
    are returned unchanged. rest is sorted by pitch."""
    vel = {i: _velocity_rank(rec[i]["path"]) for i in rest}
    if all(v is None for v in vel.values()):
        return None
    notes = defaultdict(list)
    for i in rest:
        t = rec[i]["tune"]
        notes[("t", int(round(t))) if t is not None else ("i", i)].append(i)
    best = [max(g, key=lambda i: (vel[i] if vel[i] is not None else -1, rec[i]["path"])) for g in notes.values()]
    best.sort(key=lambda i: (rec[i]["tune"] is None, rec[i]["tune"] or 0, rec[i]["path"]))
    if room < len(best):
        pos = sorted({int(round(x)) for x in np.linspace(0, len(best) - 1, room)})
        return [best[p] for p in pos]
    more = sorted((i for i in rest if i not in set(best)),
                  key=lambda i: (-(vel[i] if vel[i] is not None else -1), rec[i]["path"]))
    return best + more[:room - len(best)]


def _spread_pick(rest, rec, room):
    """`room` of a set's files: the loudest layer of each note (_prefer_loud_layers), else
    spread across the register. rest is sorted by pitch."""
    if room >= len(rest):
        return list(rest)
    pick = _prefer_loud_layers(rest, rec, room)
    if pick is None:
        pos = sorted({int(round(x)) for x in np.linspace(0, len(rest) - 1, room)})
        pick = [rest[p] for p in pos]
    return pick


def _cap_siblings_fill(rest, rec, room):
    """`room` more of a set's files (rest sorted by pitch): C notes first, then spread."""
    cs = [i for i in rest if rec[i].get("name_pc") == 0]
    pick = _spread_pick(cs, rec, min(room, len(cs))) if cs else []
    if len(pick) < room:
        pick += _spread_pick([i for i in rest if i not in set(pick)], rec, room - len(pick))
    return pick


def _outside_spread(r, rng):
    """True when a set's note, as exported (its retune added), is outside `rng` (MIDI):
    by Sononym's root when it's sure, else by pYIN's (`own_root`, Fourier's own analysis;
    it hears 30 Hz to 2 kHz, so it can't vouch for a note beyond them) or the name's note.
    A name's octave may count from C3 = 60 or C4 = 60: it's outside only when it is either
    way."""
    lo, hi = rng
    shift = r.get("retune") or 0.0
    if r.get("tune") is not None:
        return not lo <= round(r["tune"] + shift) <= hi
    if r.get("own_root") is not None and not lo <= round(r["own_root"] + shift) <= hi:
        return True
    n = _name_root_midi(os.path.basename(r.get("path") or ""))
    return n is not None and (round(n + shift) + 12 < lo or round(n + shift) > hi)


def _cap_siblings(idxs, rec, cap=SIBLING_CAP, key=None, spread=None, why=None):
    """At most `cap` files of one multisample set in a folder (key, a path's group: by default
    identity.patch_key, a set or one named patch's takes; the build passes identity.cap_key),
    spread across the set's register (lowest, highest, then between) within `spread` (MIDI
    notes, SET_SPREAD_RANGE in a tonal category: notes outside it only when the set has no
    more inside), loudest velocity layer first (_prefer_loud_layers). A Keep always stays;
    files that belong to no set are untouched. `why`, a dict, gets each file left out:
    {sample id: [cap, names the set keeps in the folder]} (the why log's sibling_capped)."""
    key = key or _id.patch_key
    sets, keep = defaultdict(list), []
    for i in idxs:
        k = key(rec[i]["path"])
        (sets[k] if k else keep).append(i)
    for g in sets.values():
        pins = [i for i in g if rec[i].get("pin")]
        rest = sorted((i for i in g if not rec[i].get("pin")),
                      key=lambda i: (rec[i]["tune"] is None, rec[i]["tune"] or 0, rec[i]["path"]))
        room = max(0, cap - len(pins))
        far = [i for i in rest if _outside_spread(rec[i], spread)] if spread else []
        if far and room < len(rest):
            rest = [i for i in rest if i not in set(far)]
            if room > len(rest):
                pins, room = pins + rest + _spread_pick(far, rec, room - len(rest)), 0
                rest = []
        if 0 < room < len(rest) and len({_rating_rank(rec[i]) for i in rest}) > 1:
            def pick_some(ids, n):
                some: list = []
                for was in ([i for i in ids if _held(rec[i])], [i for i in ids if rec[i].get("incumbent")]):
                    was = [i for i in was if i not in set(some)]
                    some += _spread_pick(was, rec, min(n - len(some), len(was)))
                return some + _spread_pick([i for i in ids if i not in set(some)], rec, n - len(some))
            keep += pins + _by_rating(rest, room, rec, pick_some)
            continue
        # the previous build's picks of the set first (stable picks), then as below
        inc = [i for i in rest if rec[i].get("incumbent")]
        if inc and 0 < room < len(rest):
            mine = [i for i in inc if _held(rec[i])]            # (the ones you rated 4 or 3 yourself before those)
            ipick = _spread_pick(mine, rec, min(room, len(mine)))
            ipick += _spread_pick([i for i in inc if i not in set(ipick)], rec, min(room, len(inc)) - len(ipick))
            left = room - len(ipick)
            rest2 = [i for i in rest if i not in set(ipick)]
            keep += pins + ipick + (_cap_siblings_fill(rest2, rec, left) if left > 0 else [])
            continue
        # a set's C notes first (retuned to C anyway: they need no shift)
        cs = [i for i in rest if rec[i].get("name_pc") == 0]
        if cs and 0 < room < len(rest):
            pick = _spread_pick(cs, rec, min(room, len(cs)))
            left = room - len(pick)
            if left > 0:
                pick += _spread_pick([i for i in rest if i not in set(pick)], rec, left)
        elif room >= len(rest):
            pick = rest
        elif room == 0:
            pick = []
        else:
            pick = _spread_pick(rest, rec, room)
        keep += pins + pick
    if why is not None:
        ks = set(keep)
        for g in sets.values():
            gone = [i for i in g if i not in ks]
            names = sorted(os.path.basename(rec[i]["path"] or "") for i in g if i in ks)
            for i in gone:
                why[rec[i]["id"]] = [cap, names]
    return sorted(keep)


def _phrase_inst_label(name, ab_tags=()):
    """The instrument a phrase's filename names ("Riff_120_A_Guitar" -> "guitar"), else None."""
    stem = os.path.splitext(os.path.basename(name or ""))[0]
    for rx, lab in PHRASE_INSTRUMENTS:
        if rx.search(stem):
            return lab
    return None


def _tempo_band_groups(bpms, edges, min_n):
    """Record indices grouped into tempo bands [lo, hi) in tempo order, unknown tempo
    last. A band with fewer than min_n members merges into the neighbor whose median
    tempo is nearer (a thin 130-150 tops band joins 125-130 techno, not 150+ dnb)."""
    bands = [[lo, hi, []] for lo, hi in zip(edges[:-1], edges[1:])]
    unknown = []
    for i, t in enumerate(bpms):
        for b in bands:
            if t is not None and b[0] <= t < b[1]:
                b[2].append(i)
                break
        else:
            unknown.append(i)
    bands = [b for b in bands if b[2]]
    while len(bands) > 1:
        small = [j for j, b in enumerate(bands) if len(b[2]) < min_n]
        if not small:
            break
        j = min(small, key=lambda x: (len(bands[x][2]), x))
        med = lambda x: float(np.median([bpms[i] for i in bands[x][2]]))
        k = min((x for x in (j - 1, j + 1) if 0 <= x < len(bands)),
                key=lambda x: (abs(med(x) - med(j)), len(bands[x][2]), x))
        a, b = sorted((j, k))
        bands[a] = [bands[a][0], bands[b][1], bands[a][2] + bands[b][2]]
        del bands[b]
    out = [b[2] for b in bands]
    if unknown:
        out.append(unknown)
    return out


def _cap_folders(groups, keys, P, cap, min_per_key=1):
    """Merge the smallest folder into the nearest (CLAP centroid) folder with the same
    key until at most `cap` remain. A None key is never merged (tempo folders keep their
    BPM label true); a key down to `min_per_key` folders is kept (a band never
    disappears, and keeps its guaranteed folders)."""
    groups = [list(g) for g in groups]
    keys = list(keys)
    while len(groups) > cap:
        cents = [P[g].mean(0) for g in groups]
        cents = [c / (np.linalg.norm(c) + 1e-9) for c in cents]
        order = sorted(range(len(groups)), key=lambda j: (len(groups[j]), j))
        done = False
        for i in order:
            mates = [j for j in range(len(groups)) if j != i and keys[j] is not None and keys[j] == keys[i]]
            if not mates or len(mates) + 1 <= min_per_key:
                continue
            j = max(mates, key=lambda m: (float(cents[i] @ cents[m]), -m))
            groups[j] = sorted(groups[j] + groups[i])
            del groups[i]; del keys[i]
            done = True
            break
        if not done:
            break
    return groups


def _merge_small_groups(groups, bands, P, min_n, keep_per_band=1, measure=None):
    """Merge each group under min_n records into the nearest group (CLAP centroid) of the
    same band, smallest first, keeping at least keep_per_band groups a band. `measure`
    (groups, bands) -> sizes judges a group by something other than its record count
    (the files the budget will give it)."""
    groups, bands = [list(g) for g in groups], list(bands)
    stuck = set()
    while True:
        size = measure(groups, bands) if measure else [len(g) for g in groups]
        small = [j for j, g in enumerate(groups) if size[j] < min_n and j not in stuck]
        if not small:
            return groups
        j = min(small, key=lambda x: (size[x], x))
        mates = [m for m in range(len(groups)) if m != j and bands[m] == bands[j]]
        if not mates or len(mates) + 1 <= keep_per_band:
            stuck.add(j)
            continue
        cj = P[groups[j]].mean(0); cj = cj / (np.linalg.norm(cj) + 1e-9)

        def _cos(m):
            cm = P[groups[m]].mean(0)
            return float(cj @ (cm / (np.linalg.norm(cm) + 1e-9)))
        m = max(mates, key=lambda x: (_cos(x), -x))
        groups[m] = sorted(groups[m] + groups[j])
        del groups[j]; del bands[j]
        stuck = {s if s < j else s - 1 for s in stuck if s != j}


def _split_capped_groups(groups, P, planned, ceil, fmax, rec, max_splits=6):
    """Split (KMeans, 2) the largest group the budget would fill to `ceil` while its pool
    holds at least twice that, until none is left or fmax folders; both halves must be
    at least FOLDER_MIN_FILES. Bands stay whole (a half keeps its group's records)."""
    from sklearn.cluster import KMeans
    groups = [list(g) for g in groups]
    # a previous build's folder, kept whole (stable picks), isn't split again
    stuck = set()
    for g in groups:
        pf = Counter(rec[i].get("prev_family") for i in g if rec[i].get("prev_family"))
        if pf and pf.most_common(1)[0][1] >= max(FOLDER_MIN_FILES, 0.8 * sum(pf.values())):
            stuck.add(tuple(g))
    for _ in range(max_splits):
        if len(groups) >= fmax:
            break
        bands = [Counter(rec[i].get("band") for i in g).most_common(1)[0][0] if g else None for g in groups]
        plan = planned(groups, bands)
        big = [j for j, a in enumerate(plan) if a >= ceil and len(groups[j]) >= 2 * ceil
               and tuple(groups[j]) not in stuck]
        if not big:
            break
        j = max(big, key=lambda j: (len(groups[j]), -j))
        g = groups[j]
        with _limit_threads():
            lab = KMeans(n_clusters=2, n_init=4, random_state=CURATION_SEED).fit(P[g]).labels_
        a = [g[k] for k in range(len(g)) if lab[k] == 0]
        b = [g[k] for k in range(len(g)) if lab[k] == 1]
        if min(len(a), len(b)) < FOLDER_MIN_FILES:
            stuck.add(tuple(g))
            continue
        groups[j:j + 1] = [sorted(a), sorted(b)]
    return groups


def _cluster_by_tempo(P, bpms, edges, floor, kmax=30, kmin=8, kdiv=800, files=None, per_folder=None,
                      seedfn=None, band_min=None, shares=None):
    """Sound clusters WITHIN tempo bands. The total family count follows the usual
    _cluster rule and is split across bands by size; or, given `files` (the files these
    records will yield) and `per_folder`, a band gets one folder per `per_folder` files it
    will hold (narrow tempo bands: one folder each unless it's big), by size or as `shares`
    says, one a band in tempo order, with a tenth to spare. A tempo band keeps its
    own folder from band_min candidates (TEMPO_BAND_MIN; less in a library-scaled build)."""
    n = len(P)
    k0 = int(min(kmax, max(kmin, round(n / kdiv))))
    groups = []
    for z, idx in enumerate(_tempo_band_groups(bpms, edges, TEMPO_BAND_MIN if band_min is None else band_min)):
        nb = len(idx)
        if files and per_folder:
            hold = files * nb / n if shares is None else 1.1 * shares[z]
            kb = max(1, min(int(np.ceil(hold / per_folder)), nb // max(floor, 1)))
        else:
            kb = max(1, min(int(round(k0 * nb / n)), nb // max(floor, 1)))
        if kb <= 1:
            groups.append(list(idx))
            continue
        init = seedfn(list(idx)) if seedfn else None
        if init is not None and len(init[0]) != kb:
            init = None
        sub, _ = _cluster(P[idx], kmax=kb, kmin=kb, kdiv=1, init=init)
        groups.extend([[idx[i] for i in g] for g in sub])
    return groups, k0


def _by_rating(ids, want, rec, pick):
    """`want` of ids (indices into rec), a rating at a time: pick(ids, n) chooses among the files
    of one rating. Each rating keeps its own files of the previous build first, so a rebuild with
    the same ratings picks the same files. With no 3s or 2s it's pick(ids, want)."""
    ranks = sorted({_rating_rank(rec[i]) for i in ids})
    if len(ranks) < 2:
        return pick(ids, want)
    got: list = []
    for rank in ranks:
        some = [i for i in ids if _rating_rank(rec[i]) == rank]
        if len(got) < want:
            got += pick(some, min(want - len(got), len(some)))
    return got


def _spread_keep(P, want, inc=None, cost=None, must=None):
    """Positions (into P) of `want` CLAP-spread picks: KMeans into `want` groups, each group's
    point closest to its centre (or lowest `cost(p, centre)`). With incumbents (`inc`, a bool
    per point: files the previous build kept; without them a pool change of a few files
    can re-pick a large share of the library, because KMeans groups shift with the pool):
    more incumbents than slots, the most spread-out of them (`must`'s, a bool per point, first); fewer, all of them, and the other slots go to the
    groups no incumbent covers, largest first, so newcomers fill gaps."""
    from sklearn.cluster import KMeans
    n = len(P)
    if want <= 0:
        return []
    if want >= n:
        return list(range(n))
    cost = cost or (lambda p, centre: float(np.linalg.norm(P[p] - centre)))

    def fit(ps, k):
        with _limit_threads():
            return KMeans(n_clusters=k, random_state=CURATION_SEED, n_init=3).fit(P[ps])

    def medoids(ps, k):
        if k >= len(ps):
            return list(ps)
        km = fit(ps, k)
        out = []
        for sc in range(k):
            mem = [ps[q] for q in range(len(ps)) if km.labels_[q] == sc]
            if mem:
                out.append(min(mem, key=lambda p: cost(p, km.cluster_centers_[sc])))
        return out

    kept = [p for p in range(n) if inc is not None and inc[p]]
    if not kept:
        return medoids(list(range(n)), want)
    if len(kept) >= want:
        sure = [p for p in kept if must is not None and must[p]]
        if not sure or len(sure) >= want:
            return medoids(sure or kept, want)
        return sure + medoids([p for p in kept if not must[p]], want - len(sure))
    rest = [p for p in range(n) if not inc[p]]
    need = want - len(kept)
    km = fit(list(range(n)), want)
    covered = {int(km.labels_[p]) for p in kept}
    size = Counter(int(km.labels_[p]) for p in rest)
    out = []
    for sc in sorted((sc for sc in range(want) if sc not in covered), key=lambda sc: (-size[sc], sc)):
        if len(out) >= need:
            break
        mem = [p for p in rest if km.labels_[p] == sc]
        if mem:
            out.append(min(mem, key=lambda p: cost(p, km.cluster_centers_[sc])))
    if len(out) < need:
        taken = set(out)
        out += medoids([p for p in rest if p not in taken], need - len(out))
    return kept + out


def _allocs_for_incumbents(allocs, clusters, rec, sizes, floor, ceil, keep_bands=()):
    """Move folder slots toward the previous build's files: a folder holding more
    incumbents than its allocation gets up to that many (within `ceil` and its pool), paid
    for by newcomer slots of folders in the same band (never below their incumbents or
    `floor`), so the category and each band keep their totals (budgets, band shares). The ones you
    rated 4 or 3 yourself first, at the cost of the others."""
    allocs = list(allocs)
    mine = [sum(1 for i in c["idxs"] if _held(rec[i]) and rec[i]["clip"] == 0) for c in clusters]
    inc = [sum(1 for i in c["idxs"] if rec[i].get("incumbent") and rec[i]["clip"] == 0) for c in clusters]
    groups = defaultdict(list)
    for j, c in enumerate(clusters):
        if c.get("band") not in keep_bands:
            groups[c.get("band")].append(j)
    for js, had in ((js, had) for had in (mine, inc) for js in groups.values()):
        for j in sorted(js, key=lambda j: (-(had[j] - allocs[j]), j)):
            want = min(had[j], ceil, sizes[j])
            while allocs[j] < want:
                donors = [d for d in js if d != j and allocs[d] > max(had[d], floor)]
                if not donors:
                    break
                d = max(donors, key=lambda d: (allocs[d] - max(inc[d], floor), allocs[d] - max(had[d], floor), -d))
                allocs[d] -= 1
                allocs[j] += 1
    return allocs


def _medoid_cost(i, centre, rec, P):
    return (float(np.linalg.norm(P[i] - centre)) - 0.03 * (rec[i]["sup"] - 1)
            - QUAL_WEIGHT * rec[i]["qual"] - FAVOR_WEIGHT * rec[i]["fav"]
            - CHANCE_WEIGHT * rec[i].get("chance", 0.0) + LEAN_WEIGHT * _tie(rec[i]))


def _shortlist(ids, want, rec):
    """The unrated files of ids a folder chooses `want` from: the likeliest SHORTLIST a place, and
    the previous build's among the likeliest STAY_ON_LIST (all of them when it followed the same
    ratings: `settled`) and those you rated 4 or 3 yourself (`_held`), with those as likely as the last one. All of ids where there are no
    chances (curate/taste.py), or when they're rated: a rating isn't a guess."""
    if any(rec[i].get("chance") is None or rec[i].get("level") for i in ids):
        return ids
    chance = sorted((rec[i]["chance"] for i in ids), reverse=True)
    new, old = (chance[min(len(ids), max(1, int(np.ceil(k * want)))) - 1] - SAME_CHANCE
                for k in (SHORTLIST, STAY_ON_LIST))
    return [i for i in ids if rec[i].get("settled") or _held(rec[i]) or rec[i]["chance"] >= (old if rec[i].get("incumbent") else new)]


def _stable_pick(idxs, want, rec, P, stable=True):
    """`want` files of idxs by _spread_keep, nudged toward corroborated, higher-quality and
    favored sources; the previous build's files ("incumbent") first when `stable`. The files you
    rated 3 come before those, and the ones you rated 2 only fill what the others leave
    (_by_rating). Where your ratings give chances, the unrated ones come off a _shortlist."""
    pool = [i for i in idxs if rec[i]["clip"] == 0] or list(idxs)
    if want <= 0:
        return []

    def pick(ids, n):
        first = sorted((i for i in ids if rec[i].get("even") is not None), key=lambda i: (rec[i]["even"], i))[:n]
        if len(first) >= min(n, len(ids)):              # (chosen already, spread over the category: even.py)
            return first
        ids = _shortlist(ids, n, rec)
        inc = [_stays(rec[i]) for i in ids] if stable else None
        if first:
            chosen = set(first)
            inc = [i in chosen for i in ids]
        pos = _spread_keep(P[ids], n, inc, cost=lambda p, centre: _medoid_cost(ids[p], centre, rec, P),
                           must=[_held(rec[i]) for i in ids] if stable else None)
        return [ids[p] for p in pos]
    return _by_rating(pool, want, rec, pick)


def _cluster(P, kmax=30, kmin=8, kdiv=800, init=None):
    """KMeans families, near-identical centroids merged. `init`: the previous build's folders
    as (centroids, folder index per point or -1); when their count fits [kmin, kmax], each
    previous file stays with its folder and a newcomer joins the nearest centroid, so folders
    stay put when the pool barely changed (stable picks)."""
    from sklearn.cluster import KMeans
    n = len(P)
    k0 = int(min(kmax, max(kmin, round(n / kdiv))))
    if init is not None and not isinstance(init, np.ndarray):
        init, fixed = init                       # (centroids, previous folder per point or -1)
    else:
        fixed = None
    if init is not None and max(1, kmin) <= len(init) <= kmax and len(init) <= n:
        # the previous folders: their files stay together, newcomers join the nearest
        k0 = len(init)
        lab = np.argmin(((P[:, None, :] - init[None, :, :]) ** 2).sum(-1), axis=1)
        if fixed is not None:
            lab = np.where(np.asarray(fixed) >= 0, np.asarray(fixed), lab)
        k0 = int(lab.max()) + 1
    else:
        with _limit_threads():
            lab = KMeans(n_clusters=k0, random_state=CURATION_SEED, n_init=5).fit_predict(P)
    raw = {c: [i for i in range(n) if lab[i] == c] for c in range(k0)}
    cen = {c: P[raw[c]].mean(0) for c in raw}
    Cn = np.array([cen[c] / (np.linalg.norm(cen[c]) + 1e-9) for c in range(k0)])
    par = list(range(k0))

    def find(x):
        while par[x] != x:
            par[x] = par[par[x]]; x = par[x]
        return x

    for a in range(k0):
        for b in range(a + 1, k0):
            if float(Cn[a] @ Cn[b]) > MERGE_COS:
                par[find(a)] = find(b)
    grp = defaultdict(list)
    for c in range(k0):
        grp[find(c)].append(c)
    return [[i for c in g for i in raw[c]] for g in grp.values()], k0

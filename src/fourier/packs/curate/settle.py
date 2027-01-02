"""A build after the first starts from the last one: a pick stays, in its folder, until you ask for a change.

You ask by rating a sound (a 4 brings it in; a 2, a 1 or a Misfiled takes it out), by raising
SLOW_LOOP_SHARE, or with FOURIER_REPICK or FOURIER_SWEEP. A 3 asks for nobody's place. A 2
has to win its place again at every build, however long ago you gave it.

By the time a category's picks are made, the steps before have weighed the whole library again, and a new
file can have pushed out an old pick on the way. put_back undoes each such swap; old_folders then puts
every pick back where it was, under that folder's name. With no previous build neither does anything.
"""
from __future__ import annotations

import re
from collections import Counter, defaultdict
from itertools import zip_longest

import numpy as np

from .. import naming, why_log
from ..curate_config import CATEGORIES, FAMILY_NAME_MAX, FOLDER_MAX, LOOPS_APART, MONO_CATS, QUIET_RMS_DB, SLOW_LOOP_SHARE
from .audio import _export_policy, _process_audio, _rms_db
from .copies import CROSS_COPY_COS, _copies_within, _copy_vectors, _same_recording, _tempo_apart
from .notes import _held, _stays, _tie
from .sticky import _previous, _previous_folders, _previous_picks, _previous_setting, _repicked


def put_back(b) -> None:
    """Puts back each pick of the last build that still qualifies, in place of a new file that's no 4 or in an
    empty place. One you like (notes._held) always comes back: where 4s took every place, one you haven't rated
    goes for it. Another doesn't if it repeats a pick that stays. A category holds as many files as last time, and
    more only as its budget grew, the last build ran out of files to fill it, or you like them all."""
    afresh, had = b.category in _repicked(), sum(len(c["_pick"]) for c in b.clusters)
    if not b.prev_srcs:
        b.filled = min(b.budget, had)
        return
    places = had if afresh else len(b.prev_srcs) + b.budget - _filled(b)        # (afresh, only the ones you like are here to come back)
    rec, at = b.rec, {i: c for c in b.clusters for i in c["_pick"]}
    home = {i: c for c in b.clusters for i in c["idxs"]}
    new = {i for i in at if not rec[i].get("incumbent") and not rec[i].get("pin")}
    slow = set() if afresh else _slow_loops_due(b, at, new)
    new -= slow
    # (where there's no room for all of them: the ones you like, then the likeliest; one rated 2, only where a place is left)
    out = sorted((i for i in home if i not in at and rec[i].get("incumbent") and rec[i]["clip"] == 0),
                 key=lambda i: (not _held(rec[i]), not _stays(rec[i]), -rec[i].get("chance", 0.0), rec[i]["path"]))
    # (where a copy in another category left a place empty, it stays empty)
    liked = lambda k: _tie(rec[k]) < 0       # noqa: E731
    gone = set(sorted(new, key=lambda k: (liked(k), rec[k].get("chance", 0.0), -(rec[k].get("even") or 0), rec[k]["path"]))[:max(0, len(at) - places)])
    for k in gone:
        at.pop(k)["_pick"].remove(k)
    new -= gone
    empty = places - len(at)
    repeats = _repeats(b, out, at) if out else {}
    back, unseated = set(), []

    def trade(leave, i=None):
        """Seats the old pick i, or nothing, in place of these."""
        for k in leave:
            at.pop(k)["_pick"].remove(k)
        new.difference_update(leave)
        gone.update(leave)
        back.difference_update(leave)
        if i is not None:
            home[i]["_pick"].append(i)
            at[i] = home[i]
            back.add(i)

    for i in out:
        same = repeats[i] & (new if _held(rec[i]) else at.keys())
        if same - new or not _stays(rec[i]) and (same or empty <= 0):
            continue
        if same:
            leave = same
        elif empty > 0:
            leave = set()
        elif new or _held(rec[i]):      # (the file most like it: of its folder, else of its band)
            unrated = new or {k for k in at if k not in slow and not rec[k].get("pin") and not _held(rec[k])}
            leave = set(sorted(unrated, key=lambda k: (not liked(k), at[k] is home[i], rec[k].get("band") == rec[i].get("band"),
                                                       -rec[k].get("chance", 0.0), rec[k].get("even") or 0, rec[k]["path"]))[-1:])
        else:
            unseated.append(rec[i]["id"])
            continue
        trade(leave, i)
        empty += len(leave) - 1
    low = [i for i in out if i not in at and not _stays(rec[i]) and not repeats[i] & at.keys()]
    for k, i in zip(_lost_later(b, sorted(new)) if low else (), low):
        trade({k}, i)
    full = _over_full(b, at)
    left = [i for i in out if i not in at and _stays(rec[i]) and not repeats[i] & at.keys() and rec[i].get("band") not in full.values()]
    for k, i in zip_longest(full, left[:len(full)]):
        trade({k}, i)
    b.filled = min(b.budget, had) if afresh else b.budget - max(0, places - len(at))
    _correct_why(b, {rec[i]["id"] for i in back}, {rec[i]["id"] for i in gone})
    if back:
        b.log(f"{b.category}: {len(back)} of the last build's picks put back")
    if slow and unseated:
        b.why["slow_share"] = dict.fromkeys(unseated[-len(slow):])
        b.log(f"{b.category}: {len(slow)} places go to slow loops (SLOW_LOOP_SHARE was {_previous_setting('SLOW_LOOP_SHARE', 0.0)})")


def _filled(b) -> int:
    """How much of its budget the last build filled. A build from before it said so had that budget, or all its pool held."""
    was = _previous(b.category)
    budget = dict((_previous_setting("BUDGETS", None) or {}).get("$dict", ())).get(b.category, b.budget)
    return was.get("filled", min(budget, was.get("source_samples", budget)))


def _elsewhere(b) -> tuple:
    """(paths, their vectors) of the last build's picks in the other categories."""
    old = _copy_vectors({p for c in CATEGORIES if c != b.category for p in _previous_picks(c)})
    return list(old), np.array([v for _id, v in old.values()], dtype="float32")


def _lost_later(b, new, elsewhere=None) -> list:
    """The new files a later step would leave out, with nothing in their place: near-silent once exported, or the
    recording of another category's pick (copies._cross_copies)."""
    import soundfile as sf
    how, (lead, tail) = _export_policy(b.cfg["kind"])
    paths, V = elsewhere or _elsewhere(b)

    def lost(r):
        near = np.flatnonzero(V @ b.emb_n[r["row"]] >= CROSS_COPY_COS) if paths else ()
        if any(_same_recording(r["path"], paths[j]) for j in near):
            return True
        if how != "peak" or b.cfg["kind"] == "waves" or not b.loudness:
            return False
        try:
            y, sr = sf.read(r["path"])
        except (OSError, RuntimeError) as e:            # (the export copies it as it is, and verify names it)
            b.log(f"{b.category}: {r['path']} can't be read ({e})")
            return False
        return _rms_db(_process_audio(y, sr, b.cfg["kind"], lead, tail, how, mono=b.category in MONO_CATS)) < QUIET_RMS_DB
    return [k for k in new if lost(b.rec[k])]


def _over_full(b, at) -> dict:
    """{an unrated pick that leaves: its band}, where 4s bring a band more files than its folders hold and the category
    has all the folders it may (limits.FOLDER_MAX): a 4 takes a place in its own band."""
    if b.cfg.get("kind") == "loop":
        return {}
    bands, folders, out = defaultdict(list), dict(_previous_folders(b.category).values()), {}
    for i in at:
        bands[b.rec[i].get("band")].append(b.rec[i] | {"i": i})
    for band, rs in bands.items():
        room = b.ceil * (sum(x == band for x in folders.values()) + max(0, FOLDER_MAX - len(folders)))
        some = sorted((r for r in rs if not r.get("pin") and not _held(r)), key=lambda r: (bool(r.get("incumbent")), r.get("chance", 0.0), r["path"]))
        out.update({r["i"]: band for r in some[:max(0, len(rs) - room)]})
    return out


def _repeats(b, some, picks) -> dict:
    """{i of some: the files among some and the picks that hold its recording, or its set's note on the same C}."""
    rec, ps = b.rec, sorted({*some, *picks})
    of: dict = {i: set() for i in ps}
    loop = b.cfg.get("kind") == "loop"
    pairs = [(ps[x], ps[y]) for x, y in _copies_within(
        [rec[i]["path"] for i in ps], b.emb_n[[rec[i]["row"] for i in ps]], new={ps.index(i) for i in some},
        apart=(lambda x, y: _tempo_apart(rec[ps[x]], rec[ps[y]])) if loop else None,
        durs=[rec[i].get("dur") for i in ps], audio=b.cfg.get("kind") != "waves")]
    by_id = {rec[i]["id"]: i for i in ps}
    pairs += [(by_id[s], by_id[k]) for s, k in (b.note_ids or {}).items() if s in by_id and k in by_id]
    for x, y in pairs:
        of[x].add(y)
        of[y].add(x)
    return of


def _slow_loops_due(b, at, new) -> set:
    """The new slow loops that a raised SLOW_LOOP_SHARE brings in: as many as the old picks are short of it,
    the likeliest first."""
    if not b.slow or SLOW_LOOP_SHARE <= _previous_setting("SLOW_LOOP_SHARE", 0.0):
        return set()
    want = sum(b.shares[z] for z in b.slow)
    have = sum(r.get("zone") in b.slow and (_stays(r) or i in at and i not in new) for i, r in enumerate(b.rec))
    some = sorted((i for i in new if b.rec[i].get("zone") in b.slow), key=lambda i: (-b.rec[i].get("chance", 0.0), b.rec[i]["path"]))
    return set(some[:max(0, want - have)])


def _correct_why(b, back, gone) -> None:
    """The why log after a swap: what came back was left out for nothing, and a file left out for one that is
    gone now was left out for the budget."""
    left_for = {**(b.why.get("copy") or {}), **(b.note_ids or {})}
    for reason, got in b.why.items():
        if reason == why_log.ADMITTED:
            continue
        before = len(got)
        for sid in [s for s in got if s in back or reason in ("copy", "one_note_per_c") and left_for.get(s) in gone]:
            del got[sid]
        if reason in b.stats and len(got) < before:
            b.stats[reason] = len(got)


def tempo_fits(folder, bpm) -> bool:
    """Whether a folder's name allows a loop's tempo, as verify reads it (check_records)."""
    said = re.search(r"(?:^|-)(\d{3})(?:-(\d{3}))?bpm(?:-|$)", folder)
    if not said or not bpm:
        return True
    lo, hi = int(said[1]), int(said[2] or said[1])
    return lo - 0.5 <= bpm <= hi + 0.5 if said[2] else abs(bpm - lo) <= 2.5


def old_folders(b) -> None:
    """Puts every pick of the last build back in its folder, under that folder's name (shortened when names may
    no longer be that long), unless its band or its tempo now rules the folder out, or it's one of tops whose name doesn't start with the word. A new one joins the folder most of the picks around it came from, else the
    one that sounds most like it; with none that can take it, it gets a folder of its own."""
    was = {} if b.category in _repicked() else _previous_folders(b.category)
    rec, picks = b.rec, defaultdict(list)
    bpm = lambda i: rec[i].get("bpm_fold") or rec[i].get("bpm")      # noqa: E731
    old: dict = {}                      # pick -> its folder in the last build
    for i in sorted(i for c in b.clusters for i in c["_pick"]):
        folder, band = was.get(rec[i]["path"], (None, None))
        if folder and band == rec[i].get("band") and tempo_fits(folder, bpm(i)) and (band not in LOOPS_APART or folder.startswith(f"{band}-")):
            old[i] = folder
            picks[folder].append(i)
    if not old:
        return
    # what a folder's name doesn't say (its traits, its source) comes from the new folder that shares most picks with it
    folders, left = {}, list(b.clusters)
    for name in sorted(picks, key=lambda f: (-len(picks[f]), f)):
        c = max(left or b.clusters, key=lambda c: len(set(c["_pick"]) & set(picks[name])))
        folders[name] = {**c, "idxs": c["idxs"] if any(c is x for x in left) else [], "_pick": picks[name],
                         "name": name if len(name) <= FAMILY_NAME_MAX else naming.fit_name(name, FAMILY_NAME_MAX, {f.lower() for f in picks})}
        left = [x for x in left if x is not c]

    def takes(c, i):
        return len(c["_pick"]) < b.ceil and tempo_fits(c["name"], bpm(i)) and rec[c["_pick"][0]].get("band") == rec[i].get("band")

    def likeness(c, i):
        return float(b.emb_n[[rec[k]["row"] for k in c["_pick"]]].mean(0) @ b.emb_n[rec[i]["row"]])
    for c in b.clusters:
        near = [f for f, _n in Counter(old[k] for k in c["_pick"] if k in old).most_common(1)]
        own = None
        for i in [i for i in c["_pick"] if i not in old]:
            to = next((folders[f] for f in near if takes(folders[f], i)), None) or max(
                (x for x in folders.values() if takes(x, i)), key=lambda x: likeness(x, i), default=None)
            if to is None:
                if own is None or not takes(own, i):
                    name = naming.fit_name(c["name"], FAMILY_NAME_MAX, {f.lower() for f in folders})
                    own = folders[name] = {**c, "name": name, "_pick": []}
                to = own
            to["_pick"].append(i)
    b.clusters = [folders[f] for f in sorted(folders)]
    b.allocs = [len(c["_pick"]) for c in b.clusters]

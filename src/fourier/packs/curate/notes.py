"""Notes: what a sample plays and what its name says it plays.

Note tokens in names (_note_hits, _name_root_pc), the shift export retunes by (_retune_shift)
and the retuned names, multisample siblings (_sibling_key, _gather_sets), numbered sets, one
note per C (_retune_conflicts), and pYIN's readings with their cache (_detect_pitch,
_check_name_pitches, _fill_roots).
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
import threading
from collections import defaultdict

import numpy as np

from ...db.models import Sample
from ..curate_config import RETUNE_CATS, RETUNE_DETECT_CATS, RETUNE_MAX_SEMIS
from ...places import in_library, library_rel
from ...metadata.rows import fetch, sample_select
from ...metadata import resolve as _resolve   # which source each value the build uses came from
from .. import identity as _id   # what counts as the same sound (four tiers)
from .. import patches, played_pitch
from ..naming import note_name as _note_name
from ...metadata.names import _NOTE_TOKEN, _note_hits   # (the notes a name states)


def _pack_key2(path):
    """vendor/pack (first two folders under the library folder). Finer than pack_of, which
    lumps a whole non-umbrella vendor (every pack in its folder) into one pack."""
    seg = [s for s in library_rel(path or "").split("/") if s]
    return "/".join(seg[:2]) or "?"


def _number_root(r):
    """The root a numbered set's numbers are checked against (identity.number_sets): the root
    the build retunes from (Sononym's when sure), else pYIN's (Fourier's own
    analysis), so a set Sononym reads with little confidence at the bottom or top of its
    range is still one set."""
    return r.get("tune") if r.get("tune") is not None else r.get("own_root")


def _folder_number_roots(session, paths):
    """{path: root as _number_root reads it} of every file in the source folders of these
    numbered files (identity.number_sets): a numbered set is read on its whole folder, not
    only a category's candidates, so it's the same set whichever category's candidates hold
    its notes. {} without a session."""
    from sqlalchemy import or_
    folders = sorted({os.path.dirname(p) for p in paths if p and _id._number_key(p) is not None})
    if session is None or not folders:
        return {}
    want, out = set(folders), {}
    q0 = sample_select("path", "base_note", "base_note_confidence", "own_root_midi", session=session)
    for i in range(0, len(folders), 200):
        q = q0.where(or_(*[_under_folder(f)
                           for f in folders[i:i + 200]]))
        for r in fetch(session, q):
            if os.path.dirname(r.path or "") in want:
                out[r.path] = _number_root({"tune": _resolve.root(r).value,
                                            "own_root": getattr(r, "own_root_midi", None)})
    return out


def _number_items(pairs, roots=None):
    """number_sets' items: these (path, root) pairs over their folders' other files' roots
    (_folder_number_roots). A pair without a root never hides the root its folder's read
    gave the same file."""
    got = dict(roots or {})
    got.update((path, r) for path, r in pairs if r is not None or path not in got)
    return list(got.items())


def _retune_conflicts(groups, rec, roots=None):
    """{left-out index: kept index} of the notes of one multisample set that export retunes
    onto the same C (_one_per_retune_target, _one_note_per_c_picked)."""
    numbered = _id.number_sets(_number_items([(rec[i]["path"], _number_root(rec[i])) for g in groups for i in g],
                                             roots))
    by = defaultdict(list)
    for g in groups:
        for i in g:
            r = rec[i]
            if r.get("retune") is None or (r.get("root_src") != "name" and not _states_note(r["path"])
                                           and r["path"] not in numbered):
                continue              # numbered takes with a measured root may be other patches
            # the octave the name states, as the exported name says it ("Pad_A2" +3: "Pad_C3")
            src = _name_root_midi(os.path.basename(r["path"] or ""))
            if src is None:
                p = _played_note(r)
                src = None if p is None else p - r["retune"]
            k = _id.set_key(r["path"]) or numbered.get(r["path"])
            if k is None or src is None:
                continue
            by[(k, int(round(_c_played(r, src) / 12)))].append((i, int(round(src))))
    lost = {}
    for ids in by.values():
        if len({n for _, n in ids}) < 2:
            continue
        # a Keep's, else one you've rated 4 or 3 since the previous build, else that build's pick (of two, the one you
        # rated 4 or 3), else the smallest shift
        best = min(ids, key=lambda t: (not rec[t[0]].get("pin"), _claim(rec[t[0]]), not _held(rec[t[0]]),
                                       round(abs(rec[t[0]]["retune"]), 3),
                                       rec[t[0]]["tune"] is None, rec[t[0]]["tune"] or 0, rec[t[0]]["path"]))
        lost.update({i: best[0] for i, n in ids if n != best[1] and not rec[i].get("pin")})
    return lost


def _c_played(r, src=None):
    """The C a retuned record plays once exported, as MIDI: the C a pitch check renamed it for
    (`renote`, _check_name_pitches: in its name's octave, where its name plus its retune can
    sit half an octave off), else `src` (the note it was retuned from) plus its retune, else
    _played_note. None when neither is known."""
    if r.get("renote") is not None and r.get("retune") is not None:
        return float(r["renote"])
    if src is not None:
        return float(src) + r["retune"]
    return _played_note(r)


def _why_one_note(lost, rec, why):
    """why's one_note_per_c entries: {sample id: [the kept note's name, the C both play]}."""
    if why is None:
        return
    for i, b in lost.items():
        p = _c_played(rec[b])
        _c = _note_name(12 * int(round(p / 12))) if p is not None else None
        why[rec[i]["id"]] = [os.path.basename(rec[b]["path"] or ""), _c]


def _one_per_retune_target(groups, rec, why=None, roots=None):
    """Notes of one multisample set (identity.set_key) that export retunes onto the same C
    (F#2, A#2, C3, D#3 and E3 all play C3) are one sound: across a category's folders keep
    one note per set and C: a Keep's (Keeps always stay), else the one with the smallest
    shift in whole semitones, then the previous build's pick, then the exact shift and the
    set's pitch order. The kept note's other layers stay. Only notes the names state count
    (a measured root counts when the name states a note the root parser doesn't read,
    "Pad_f#34b00ff"), or bare numbers that track the measured pitch (identity.number_sets on
    every candidate's root and its folder's, _number_root: "Lead 059" / "061"; "Saw Lead 02"
    and "Saw Lead 05" may be two patches); files not retuned are untouched. RETUNE_CATS only.
    Returns (groups, how many left out). `why`, a dict, gets each note left out: {sample id:
    [the kept note's name, the C both play]} (one_note_per_c). `roots`: the candidates'
    folders' other roots (_folder_number_roots). The build runs it on its picks
    (_one_note_per_c_picked), so a note leaves only for one that ships."""
    lost = _retune_conflicts(groups, rec, roots)
    _why_one_note(lost, rec, why)
    if not lost:
        return groups, 0
    return [g2 for g2 in ([i for i in g if i not in lost] for g in groups) if g2], len(lost)


def _one_note_per_c_picked(clusters, allocs, rec, pick, why=None, roots=None, ids=None, hold=None):
    """One note per set and C (_one_per_retune_target) among a category's picks: a note leaves
    only for a note its folders keep, and a folder that lost one picks again without it
    (pick(idxs, want)), its new picks checked in turn; the kept notes stay picked. Returns how
    many left. `ids`, a dict, gets {sample id: the kept note's id} (_settle_keepers). `hold`:
    the keepers to keep picked, shared with _drop_copies; it gets this step's kept notes and
    loses one left out in turn."""
    every: dict = {}
    hold = set() if hold is None else hold
    for _ in range(50):
        lost = _retune_conflicts([c["_pick"] for c in clusters if c["_pick"]], rec, roots)
        if not lost:
            break
        every.update(lost)
        hold -= set(lost)
        hold |= set(lost.values())
        for c, want in zip(clusters, allocs):
            if any(i in lost for i in c["idxs"]):
                c["idxs"] = [i for i in c["idxs"] if i not in lost]
                if any(i in lost for i in c["_pick"]):
                    got = pick(c["idxs"], want)
                    held = [i for i in c["_pick"] if i in hold]
                    c["_pick"] = held + [i for i in got if i not in held][:max(0, want - len(held))]
    # (a note left for one that later left in turn left for the note that stayed)
    final = {}
    for i, k in every.items():
        seen = {i}
        while k in every and k not in seen:
            seen.add(k)
            k = every[k]
        final[i] = k
    _why_one_note(final, rec, why)
    if ids is not None:
        ids.update({rec[i]["id"]: rec[k]["id"] for i, k in final.items()})
    return len(final)


def _one_note_per_c_checked(clusters, rec, why=None, ids=None, roots=None):
    """One note per set and C (_retune_conflicts) among a category's picks once more, after the
    pitch checks (_check_name_pitches, _check_detected_roots, _fill_roots), which can move a
    pick onto a C a set-mate already plays (a "C3" that plays an F2 renamed C2 beside the
    set's A1 +3). The note _retune_conflicts keeps stays and the other leaves its folder,
    which isn't refilled (a new pick would need the checks again), as across categories
    (_cross_one_note). `why` and `ids` as _one_note_per_c_picked's. Returns how many left."""
    lost = _retune_conflicts([c["_pick"] for c in clusters if c["_pick"]], rec, roots)
    if not lost:
        return 0
    for c in clusters:
        c["_pick"] = [i for i in c["_pick"] if i not in lost]
    _why_one_note(lost, rec, why)
    if ids is not None:
        ids.update({rec[i]["id"]: rec[k]["id"] for i, k in lost.items()})
    return len(lost)


def _rating_rank(r) -> int:
    """0 for a file you rated 3, 2 for one you rated 2 (unless it kept its place with that), 1 for the rest: what every step that has
    more files than places sorts by, ahead of the previous build's files."""
    return 0 if r.get("level") == "good" else 2 if r.get("level") == "fine" and not _stays(r) else 1


def _tie(r) -> int:
    """-1 for a file you'd rate 4 or 3, 1 for a 2 or a 1, 0 for the rest, from the ratings that only
    teach (ratings.leans): what settles picks that are otherwise equal. The one thing it outranks is an
    unrated pick of the previous build, where a drum category has more of those than places (even.py)."""
    return -(r.get("lean") or 0)


def _held(r) -> bool:
    """A pick of the previous build that you rated 4 or 3 yourself, with a rating that only teaches, or agreed to
    keep (ratings.hold) and haven't rated low since: it isn't pinned (a rule can still take it out), but it's the
    last to go where there are fewer places."""
    return bool(r.get("incumbent") and (r.get("heard") and _tie(r) < 0
                                        or r.get("agreed") and _tie(r) <= 0 and r.get("level") != "fine"))


def _stays(r) -> bool:
    """A pick of the previous build that keeps its place. One you've rated 2 or 1 since (`said`,
    reach._said_since) has to win it again; one that won it with that rating keeps it."""
    return bool(r.get("incumbent")) and (r.get("said") or 0) >= 0


def _claim(r) -> int:
    """Which of two files that can't both stay goes first: 0 a Keep or one you've rated 4 or 3 since the last
    build, 1 a pick of that build that stays, 2 any other."""
    return 0 if r.get("pin") is True or (r.get("said") or 0) > 0 else 1 if _stays(r) else 2


def _one_per_round_robin(groups, rec):
    """Round robins of one note and velocity (identity.rr_key: names that differ only by their
    "rrN") are one sound on a sampler that plays one: across a category's folders keep one,
    a Keep's (Keeps always stay), else one rated 3, the previous build's pick, then the lowest
    round robin. Returns (groups, how many left out)."""
    by = defaultdict(list)
    for g in groups:
        for i in g:
            k = _id.rr_key(rec[i]["path"])
            if k is not None:
                by[k].append(i)
    drop = set()
    for ids in by.values():
        if len(ids) < 2:
            continue
        best = min(ids, key=lambda i: (not rec[i].get("pin"), _claim(rec[i]), _rating_rank(rec[i]), _tie(rec[i]),
                                       _id.rr_number(rec[i]["path"]), rec[i]["path"]))
        drop |= {i for i in ids if i != best and not rec[i].get("pin")}
    if not drop:
        return groups, 0
    return [g2 for g2 in ([i for i in g if i not in drop] for g in groups) if g2], len(drop)


# ---------------------------------------------------------------------------
# Multisample siblings
# ---------------------------------------------------------------------------
# Notes / velocity layers / numbered takes of one pack's patch (_sibling_key: a pack and a
# name once note, velocity and number tokens are removed): the soft-layer rule and the review
# queue's siblings, which must also sound at least loosely alike (SIBLING_COS: real siblings
# span a wide range of CLAP similarity, so the name carries the decision and CLAP only stops
# an unrelated sound). What a rating, the set cap and one note per C count as one sound is
# packs/identity.py's.
_SIB_NOTE = re.compile(r"^[a-g](?:#|b|s)?-?\d$")
# a note with a sampler's hex code after it, ending the name ("Pad_f#34b00ff")
_SIB_NOTE_CODE = re.compile(r"^[a-g](?:#|b|s)?\d(?=[0-9a-f]*[a-f])[0-9a-f]{4,8}$")
_SIB_MARK = "\x00"                    # where _sibling_key found a note (_NOTE_TOKEN)
_SIB_VAR = re.compile(r"^(?:v|vel|rr|take|layer)?\d+$|^(?:ppp|pp|p|mp|mf|f|ff|fff)$")
_SIB_GENERIC = set("""kick kicks snare snares hihat hihats clap claps perc percs cymbal crash ride shaker
conga bongo snap drum drums beat break glitch zap blip click impact riser sweep whoosh texture drone
atmos ambience foley noise sample samples sound sounds loop loops bass pads lead leads synth stab stabs
chord chords pluck keys piano organ bell bells voice vocal choir string strings brass horn tone note
oneshot shot wave cycle table pulse square sine tri triangle arp hits""".split())
SIBLING_COS = 0.75


def _gather_sets(clusters, rec, ceil, min_left=None, set_cap=None, key=None):
    """Move a sample set's stragglers (key, the set cap's: identity.patch_key by default) into
    the folder holding most of the set, within one band, while it has room (ceil), holds fewer
    than set_cap of the set (sibling_cap where that applies) and the folder left keeps
    min_left files (FOLDER_MIN_FILES). Updates each cluster's _pick and idxs; returns files
    moved."""
    from ..curate_config import FOLDER_MIN_FILES
    min_left = FOLDER_MIN_FILES if min_left is None else min_left
    key = key or _id.patch_key
    where = defaultdict(lambda: defaultdict(list))        # (band, key) -> {cluster j: [i]}
    for j, c in enumerate(clusters):
        for i in c.get("_pick") or []:
            k = key(rec[i]["path"])
            if k is not None:
                where[(c.get("band"), k)][j].append(i)
    moved = 0
    for (_, _), by_c in sorted(where.items(), key=lambda kv: (str(kv[0][0]), kv[0][1])):
        if len(by_c) < 2:
            continue
        home = max(by_c, key=lambda j: (len(by_c[j]), len(clusters[j]["_pick"]), -j))
        dst = clusters[home]
        for j in sorted(by_c):
            if j == home:
                continue
            src = clusters[j]
            for i in by_c[j]:
                if len(dst["_pick"]) >= ceil or len(src["_pick"]) - 1 < min_left \
                        or (set_cap is not None and len(by_c[home]) >= set_cap):
                    break
                by_c[home].append(i)
                src["_pick"].remove(i)
                dst["_pick"].append(i)
                if i in src["idxs"]:
                    src["idxs"] = [x for x in src["idxs"] if x != i]
                if i not in dst["idxs"]:
                    dst["idxs"] = list(dst["idxs"]) + [i]
                moved += 1
    return moved


def _sib_note(t):
    """A token of _sibling_key's that is a note: one _NOTE_TOKEN marked, or "c3", "g#1"."""
    return t == _SIB_MARK or bool(_SIB_NOTE.match(t.lower()))


def _sib_tokens(path):
    """_sibling_key's tokens of a file name (lowercase) and which of them are notes."""
    stem = os.path.splitext(os.path.basename(path or ""))[0]
    # a note the name states isn't the name, glued to it ("warmpadF#2") or below octave 0
    # ("A-1", which the split below would cut at the dash): _NOTE_TOKEN marks it first
    raw = [t for t in re.split(r"[\s_\-]+", _NOTE_TOKEN.sub(f" {_SIB_MARK} ", stem.replace("_", " "))) if t]
    # nor is a pack's 4-character ID ending the name after its note, or after the note and
    # a velocity ("Pad_F#3-XQ1Z", "Pad-C3-127-86XQ"): judged before a MIDI number glued to
    # the name comes off, so "86XQ" is still one token
    if len(raw) > 2 and re.fullmatch(r"[A-Za-z0-9]{4}", raw[-1]) and re.fullmatch(r"\d{2,3}", raw[-2]) \
            and _sib_note(raw[-3]) or len(raw) > 1 and re.fullmatch(r"[A-Z0-9]{4}", raw[-1]) and _sib_note(raw[-2]):
        raw = raw[:-1]
    # a MIDI note number glued to the name ("60Pad_Chord_C3") isn't the name
    toks = [re.sub(r"^\d+(?=[a-z])", "", t.lower()) for t in raw]
    if not any(map(_sib_note, toks)):
        # without a note, any 4-character token after a velocity-like number is taken for an
        # ID, as it always was ("Pad 127 X1Y2")
        toks = [t for i, t in enumerate(toks)
                if not (i and re.fullmatch(r"[a-z0-9]{4}", t) and re.fullmatch(r"\d{2,3}", toks[i - 1]))]
    note = [_sib_note(t) or (i == len(toks) - 1 and bool(_SIB_NOTE_CODE.match(t)))
            for i, t in enumerate(toks)]
    return toks, note


def _sibling_key(path):
    """(pack, name minus note/velocity/number tokens), or None if the remaining name
    is too generic to identify a set ("Kick 01" -> "kick")."""
    if patches.own_sounds(path):
        return None
    toks, note = _sib_tokens(path)
    kept = [t for t, n in zip(toks, note) if not n and not _SIB_VAR.match(t)]
    had_note = any(note)
    if not kept:
        return None
    if len(kept) < 2 and not had_note:
        # one word and a number is a set when the word is a patch name ("Frobnik 47",
        # "Glimmox_12"), not a generic word ("Kick 01", "Pad 3")
        if not (any(_SIB_VAR.match(t) for t in toks) and len(kept[0]) >= 4
                and kept[0] not in _SIB_GENERIC):
            return None
    # scope = the pack (vendor/pack), so stereo/mono twin folders and multisamples split
    # across subfolders are one set; outside the library fall back to the folder
    scope = _pack_key2(path) if in_library(path) else os.path.dirname(path or "")
    return (scope, " ".join(kept))


def _states_note(path):
    """True when a file name states a note (_sib_tokens): its set's notes are told apart by name."""
    return any(_sib_tokens(path)[1])


def _under_folder(folder):
    """A file directly or deeper under this folder (a LIKE with its own wildcards escaped by
    "!")."""
    pat = folder.replace("!", "!!").replace("%", "!%").replace("_", "!_")
    return Sample.path.like(pat + "/%", escape="!")


_PC = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
# a bare key with an accidental as its own token ("Stab C#", "Chord F# 01")
_KEY_TOKEN = re.compile(r"(?<![A-Za-z0-9#])([A-G])(#|b)(?![A-Za-z0-9#])")
# a minor chord's number is 6, 7, 9, 11 or 13: "Dm1", "Dm3" are a bank or patch number ("707
# Dm1 Cabasa" is a drum machine's first bank), not a chord
_CHORD_TOKEN = re.compile(r"(?<![A-Za-z])([A-G])(#|b)?(?:maj|min|m(?:(?![a-z0-9])|(?=(?:6|7|9|11|13)(?![0-9])))|dim|aug|sus\d?|add\d+|M7|6|7|9|11|13)(?![a-z])")


def _note_of(g):
    """(letter, accidental, octave, start, end) of a _NOTE_TOKEN match: the note's own span,
    without a hex code after it; the letter as the name writes it."""
    k = 1 if g.group(1) else 4 if g.group(4) else 7
    return g.group(k), g.group(k + 1), g.group(k + 2), g.start(k), g.end(k + 2)


def _name_multi_note(name):
    """True when a filename names more than one note ("Vocal B2-D3-E2 Amin", a sung
    line): no single root, so it isn't retuned."""
    stem = os.path.splitext(os.path.basename(name or ""))[0].replace("_", " ")
    return len({(n[0].upper(), n[1], n[2]) for n in map(_note_of, _note_hits(stem))}) > 1


def _note_midi(letter, acc, octv):
    return _PC[letter.upper()] + (1 if acc in ("#", "s") else -1 if acc == "b" else 0) + (int(octv) + 1) * 12


_SHARPS = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")


def _note_text(midi, lower=False):
    """A MIDI note as a name writes it ("C3", "G#2"; "c3" for a name that writes its notes
    lowercase)."""
    n = f"{_SHARPS[midi % 12]}{midi // 12 - 1}"
    return n.lower() if lower else n


def _name_root_midi(name):
    """MIDI note of a filename's note with an octave ("A2" -> 45), else None (and None for
    a name with several notes)."""
    probe = os.path.splitext(os.path.basename(name or ""))[0].replace("_", " ")
    m = _note_hits(probe)
    if not m or _name_multi_note(name):
        return None
    return _note_midi(*_note_of(m[-1])[:3])


def _played_note(r):
    """The MIDI note a tonal one-shot's record plays once exported: its root plus its retune
    (a file not retuned plays its root), or None when the root isn't known. The root is the
    measured one (Sononym's, a WAV's or pYIN's) where there is one, else the name's note."""
    src = r.get("root_midi") if r.get("root_midi") is not None else r.get("tune")
    if src is None:
        src = _name_root_midi(os.path.basename(r.get("path") or ""))
    return None if src is None else float(src) + (r.get("retune") or 0.0)


def _folder_played_note(recs):
    """A tonal folder's note (its lead, `c4-`, and base_note): the median of the notes its
    files play once exported (_played_note), on the C when at least half of them are
    retuned there; None under 5 known notes. Judged on the files the folder holds, so a
    folder of mostly retuned files is named for its C, not for the notes they came from."""
    heard = [(p, r.get("retune") is not None) for r in recs if (p := _played_note(r)) is not None]
    if len(heard) < 5:
        return None
    med = float(np.median([p for p, _ in heard]))
    if sum(rt for _, rt in heard) * 2 >= len(heard):
        return float(12 * round(med / 12))
    return med


def _retuned_stem(stem, retune):
    """A file name that says the note the file now plays: after retuning by `retune`
    semitones to C, its named note ("Pad_A2", "warmpadF#3", "Stab C#", "Dbmaj7") reads C
    ("Pad_C3", "warmpadC4", "Stab C", "Cmaj7"), so a retuned file never names a note it no
    longer plays. Names without a note are kept."""
    if retune is None or not stem:
        return stem
    probe = stem.replace("_", " ")
    m = _note_hits(probe)
    if m:
        letter, acc, octv, a, b = _note_of(m[-1])
        midi = _note_midi(letter, acc, octv) + int(round(retune))
        return stem[:a] + _note_text(midi, lower=letter.islower()) + stem[b:]
    m = list(_CHORD_TOKEN.finditer(probe)) or list(_KEY_TOKEN.finditer(probe))
    if m:
        g = m[-1]
        return stem[:g.start(1)] + "C" + stem[g.end(2) if g.group(2) else g.end(1):]
    return stem


def _renoted_stem(stem, midi):
    """A name whose note the audio contradicts (_check_name_pitches) says the note the file
    plays: its last note token becomes `midi`'s ("Pad_G3" playing a G#: "Pad_G#3")."""
    m = _note_hits(stem.replace("_", " "))
    if not m:
        return stem
    letter, _acc, _oct, a, b = _note_of(m[-1])
    return stem[:a] + _note_text(int(midi), lower=letter.islower()) + stem[b:]


_LOOSE_NOTE = re.compile(r"(?<![A-Za-z])([A-G])(#|b|s)?(-?\d)(?![0-9])")


def _renamed_detected_note(stem, retune, root_midi):
    """A file retuned by its detected pitch whose name still carries that note where the
    name parser doesn't look (after a digit: "Saw2D1") says the C it now plays ("Saw2C1").
    Only a token whose note is the detected pitch class is
    rewritten, so "mod4" or a patch code stays."""
    pc = int(round(root_midi)) % 12
    hits = [g for g in _LOOSE_NOTE.finditer(stem)
            if (_PC[g.group(1)] + (1 if g.group(2) in ("#", "s") else -1 if g.group(2) == "b" else 0)) % 12 == pc]
    if not hits:
        return stem
    g = hits[-1]
    midi = pc + (int(g.group(3)) + 1) * 12 + int(round(retune))
    return stem[:g.start(1)] + f"C{midi // 12 - 1}" + stem[g.end(3):]


def _name_root_pc(name):
    """Pitch class (0 = C) a filename names: its last note with an octave ("C#3", "Cs4",
    "Bb1"), else a chord root ("Dbmaj7", "Em"); None when it names none. Letters must be
    capitals with an octave, accidental or chord quality, so a bare letter ("Kit B", a
    pack's "C" prefix) doesn't count."""
    stem = os.path.splitext(os.path.basename(name or ""))[0].replace("_", " ")
    if _name_multi_note(name):
        return None
    m = _note_hits(stem)
    if m:
        letter, acc = _note_of(m[-1])[:2]
        letter = letter.upper()
    else:
        m = list(_CHORD_TOKEN.finditer(stem)) or list(_KEY_TOKEN.finditer(stem))
        if not m:
            return None
        letter, acc = m[-1].group(1), m[-1].group(2)
    return (_PC[letter] + (1 if acc in ("#", "s") else -1 if acc == "b" else 0)) % 12


def _retune_shift(category, filename, tune, detect=False):
    """(semitones, source) that take a tonal one-shot's root to the nearest C, or (None,
    None). The filename's note first, the detected pitch in RETUNE_DETECT_CATS (any tonal
    category with detect=True: a pYIN pitch, _fill_roots); a detected pitch that agrees
    with the name adds its fine tuning."""
    if category not in RETUNE_CATS or _name_multi_note(filename):
        return None, None
    pc, src = _name_root_pc(filename), "name"
    if pc is None:
        if (category not in RETUNE_DETECT_CATS and not detect) or tune is None:
            return None, None
        pc, src = int(round(tune)) % 12, "detect"
    d = (-pc) % 12
    if d > 6:
        d -= 12
    frac = (tune - round(tune)) if (tune is not None and int(round(tune)) % 12 == pc) else 0.0
    if d == 6 and frac < 0:
        d = -6                       # a flat F# is nearer the C below: -5.51, not +6.49
    cap = RETUNE_MAX_SEMIS.get(category)
    if cap is not None and abs(d) > cap:              # whole semitones: fine tuning never tips it
        return None, None            # a voice or acoustic this far from C keeps its pitch and note
    return round(d - frac, 3), src


def _pitch_cache_dir():
    from ...paths import home_path
    return home_path("cache", "pitch")


def _pitch_key(path, version="pyin2"):
    """The cache key of a source's pYIN reading (its path, size and mtime), or None when the
    file isn't there. pyin2: a librosa that couldn't import a module of its own cached None
    under pyin1 (librosa 0.10.0 and 0.10.1, which need pkg_resources); _pitch_read keeps a
    pyin1 pitch and reads a pyin1 None again."""
    try:
        st = os.stat(path)
    except OSError:
        return None
    return hashlib.md5(f"{path}|{st.st_size}|{st.st_mtime_ns}|{version}".encode()).hexdigest()


_PITCH_DB: dict = {}
_PITCH_LOCK = threading.Lock()


def _pitch_db():
    """This process's connection to the readings table (readings.sqlite in the pitch cache
    folder: one file for every reading), or None when it can't be opened there (nothing is
    cached then)."""
    d = _pitch_cache_dir()
    k = (os.getpid(), str(d))
    con = _PITCH_DB.get(k)
    if con is None:
        try:
            d.mkdir(parents=True, exist_ok=True)
            con = sqlite3.connect(str(d / "readings.sqlite"), timeout=60, isolation_level=None,
                                  check_same_thread=False)
            con.execute("PRAGMA journal_mode=WAL")
            con.execute("PRAGMA synchronous=NORMAL")
            con.execute("CREATE TABLE IF NOT EXISTS pitch (key TEXT PRIMARY KEY, midi REAL)")
            con.execute("CREATE TABLE IF NOT EXISTS meta (name TEXT PRIMARY KEY, value TEXT)")
            _import_json_readings(con, d)
        except (sqlite3.Error, OSError):
            con = False
        _PITCH_DB[k] = con
    return con or None


def _import_json_readings(con, d) -> None:
    """Once per pitch cache: the readings older versions kept one JSON file a source
    (<d>/<ab>/<key>.json) go into the table, in one transaction, where the table has none
    for that key. A meta row records that it ran; the files stay where they are."""
    if con.execute("SELECT 1 FROM meta WHERE name = 'json_imported'").fetchone():
        return
    con.execute("BEGIN IMMEDIATE")
    try:
        if not con.execute("SELECT 1 FROM meta WHERE name = 'json_imported'").fetchone():
            rows = []
            for f in d.glob("*/*.json"):
                try:
                    rows.append((f.stem, json.loads(f.read_text())["midi"]))
                except (OSError, ValueError, KeyError, TypeError):
                    continue
            con.executemany("INSERT OR IGNORE INTO pitch (key, midi) VALUES (?, ?)", rows)
            con.execute("INSERT INTO meta (name, value) VALUES ('json_imported', ?)", (str(len(rows)),))
        con.execute("COMMIT")
    except BaseException:
        con.execute("ROLLBACK")
        raise


def _pitch_read(path):
    """(found, MIDI pitch or None) of a source's cached pYIN reading in the readings table.
    found is None when the file isn't there. A pitch cached under the old key (pyin1) is kept
    and written under the new one; a None there may be a broken librosa's, so it's read again."""
    key = _pitch_key(path)
    if key is None:
        return None, None
    con = _pitch_db()
    if con is not None:
        try:
            with _PITCH_LOCK:
                row = con.execute("SELECT midi FROM pitch WHERE key = ?", (key,)).fetchone()
                if row is None:
                    old = con.execute("SELECT midi FROM pitch WHERE key = ?",
                                      (_pitch_key(path, "pyin1"),)).fetchone()
                    if old is not None and old[0] is not None:
                        con.execute("INSERT OR REPLACE INTO pitch (key, midi) VALUES (?, ?)",
                                    (key, old[0]))
                        row = old
            if row is not None:
                return True, row[0]
        except sqlite3.Error:
            pass
    return False, None


def _pitch_write(key, midi) -> None:
    """Keep a reading: a row of the readings table (nothing when it can't be opened)."""
    con = _pitch_db()
    if con is None:
        return
    try:
        with _PITCH_LOCK:
            con.execute("INSERT OR REPLACE INTO pitch (key, midi) VALUES (?, ?)", (key, midi))
    except sqlite3.Error:
        pass


def _detect_pitch(path):
    """MIDI pitch (float) of a tonal one-shot's steady part by pYIN, or None when it isn't
    clearly pitched (PITCH_VOICED_MIN of the frames voiced, spread under PITCH_SPREAD_MAX
    semitones). Cached by path, size and mtime under ~/.fourier/cache/pitch (_pitch_read).
    A librosa that can't import what pYIN needs raises ImportError, and nothing is cached."""
    import soundfile as sf
    from ..curate_config import PITCH_SPREAD_MAX, PITCH_VOICED_MIN
    found, midi = _pitch_read(path)
    if found is None:
        return None
    if found:
        return midi
    key = _pitch_key(path)
    midi = None
    try:
        import librosa
        info = sf.info(path)
        y, sr = sf.read(path, frames=int(info.samplerate * 3), always_2d=True)
        y = y.mean(axis=1)
        if sr != 22050:
            y = librosa.resample(y, orig_sr=sr, target_sr=22050)
            sr = 22050
        a = np.abs(y)
        if a.size and a.max() > 0:
            y = y[int(np.argmax(a > 0.1 * a.max())) + int(0.05 * sr):]      # past the attack
        if len(y) >= int(0.15 * sr):
            f0, v, p = librosa.pyin(y, fmin=30, fmax=2000, sr=sr, frame_length=2048)
            ok = v & (p > 0.5)
            if ok.mean() >= PITCH_VOICED_MIN:
                mid = librosa.hz_to_midi(f0[ok])
                q75, q25 = np.percentile(mid, [75, 25])
                if q75 - q25 <= PITCH_SPREAD_MAX:
                    midi = round(float(np.median(mid)), 2)
    except ImportError as e:            # a broken install: no reading to keep, so none is cached
        from ... import REINSTALL
        raise ImportError(f"librosa can't run pYIN ({e}): {REINSTALL}") from e
    except Exception:
        midi = None
    if key is not None:
        _pitch_write(key, midi)
    return midi


def _pc_off(midi, ref):
    """Semitones from `ref`'s pitch class to `midi`, octaves ignored: -6 to under 6."""
    return (float(midi) - float(ref) + 6.0) % 12.0 - 6.0


def _pitches_agree(a, b):
    """Two readings of a root agree when they're the same note within half a semitone,
    octaves ignored (a reading an octave off is the same note)."""
    return a is not None and b is not None and abs(_pc_off(a, b)) <= 0.5


def _pitch_conflicts(name_pc, midi):
    """True when a clearly detected pitch contradicts a filename's note: another note,
    octaves ignored. A semitone counts (a pack labelled a note off), and so does a fifth
    (a harmonic the detector can lock onto: _check_name_pitches then leaves the name be)."""
    if name_pc is None or midi is None:
        return False
    return not _pitches_agree(midi, name_pc)


def _fine_tuned(retune, off):
    """A retune's whole semitones less the cents the root sits off its note (`off`, from
    pYIN): a root 0.3 sharp of its A takes +2.7 to C. An F# goes the nearer way. pYIN reads
    on a 10-cent grid, so a change under half a step is its resolution, not the file's
    tuning: the retune stays as it was."""
    d = int(round(retune))
    if abs(d) == 6:
        d = -6 if off < 0 else 6
    new = round(d - off, 3)
    return retune if abs(new - retune) < 0.05 else new


def _check_name_pitches(idxs, rec, category=None):
    """A picked file retuned by its filename's note keeps its retune when the readings
    back it: two of the name, Sononym's root (`tune`, when sure) and pYIN's steady pitch
    (_detect_pitch) agree within half a semitone, octaves ignored. pYIN agreeing with the
    name also sets the fine tuning (its cents, not Sononym's). Otherwise the file keeps
    its pitch, and:
    - pYIN hears a fifth over the named note (that note's 3rd harmonic, which pitch
      trackers lock onto: the name may well be right): the name stays;
    - else, where Sononym and pYIN agree on another note (the pack mislabelled it), it's
      retuned by pYIN instead, within the category's cap, and named for the C it then
      plays; otherwise, with a steady pYIN pitch, it's named for the note pYIN hears, so a
      name doesn't say a note the file doesn't play (`renote`, in the name's own octave
      numbering);
    - with only Sononym against the name (no steady pYIN pitch: their record is about
      even), the name stays.
    A name alone (no steady pYIN pitch, no Sononym root) stands. Records `pitch_conflict`
    (the reading that contradicted the name). Returns how many keep their pitch or move."""
    n = 0
    cap = RETUNE_MAX_SEMIS.get(category)
    for i in idxs:
        r = rec[i]
        if r.get("root_src") != "name" or r.get("retune") is None or not r.get("path"):
            continue
        named = _name_root_midi(os.path.basename(r["path"]))
        if named is None:
            continue                  # a chord or key name ("Am", "Dmin"): pYIN reads one of its notes
        son, midi = r.get("tune"), _detect_pitch(r["path"])
        if midi is not None and not _pitch_conflicts(named, midi):
            r["retune"] = _fine_tuned(r["retune"], _pc_off(midi, named))
            continue
        if midi is None and son is None or _pitches_agree(son, named):
            continue                  # the name alone, or the name and Sononym agree
        r["retune"], r["root_src"], r["pitch_conflict"] = None, None, midi if midi is not None else son
        n += 1
        if midi is None:
            continue
        k = int(round(_pc_off(round(midi), named)))  # semitones from the named note to pYIN's
        if k == -5:
            continue                  # pYIN a fifth over the name: maybe its 3rd harmonic
        r["renote"] = named + k
        d = int(round(-_pc_off(midi, 0)))             # pYIN's note to the nearest C
        if not _pitches_agree(son, midi) or (cap is not None and abs(d) > cap):
            continue
        rt = _fine_tuned(d, _pc_off(midi, round(midi)))
        r["retune"], r["root_src"], r["root_midi"], r["renote"] = rt, "pyin", midi, named + k + d
        r.pop("pitch_conflict", None)
    return n


def _check_detected_roots(idxs, rec):
    """A picked file retuned by a detected root (Sononym's, `root_src: detect`) keeps its
    pitch unless pYIN hears a steady voiced note, the bar a pYIN root clears (_detect_pitch:
    PITCH_VOICED_MIN of the frames voiced, spread under PITCH_SPREAD_MAX), on the same note
    within half a semitone (octaves ignored): a sung phrase, a noise or a hit isn't retuned
    by a pitch read off part of it, and a root the audio contradicts (a C Sononym read as F)
    isn't followed. An agreeing pitch sets the fine tuning (pYIN's cents). A contradicted
    root records `pitch_conflict` (pYIN's pitch), so no other step retunes the file.
    Returns how many keep their pitch."""
    n = 0
    for i in idxs:
        r = rec[i]
        if r.get("root_src") != "detect" or r.get("retune") is None or not r.get("path"):
            continue
        midi = _detect_pitch(r["path"])
        son = r.get("root_midi") if r.get("root_midi") is not None else r.get("tune")
        if midi is not None and (son is None or _pitches_agree(midi, son)):
            r["retune"] = _fine_tuned(r["retune"], _pc_off(midi, round(son if son is not None else midi)))
            continue
        r["retune"], r["root_src"] = None, None
        if midi is not None:
            r["pitch_conflict"] = midi
        n += 1
    return n


def _second_reading(path, shift=0.0):
    """The pitch verify's reading (YIN, played_pitch.pitch) gives a source played `shift` semitones up, as
    its exported file is, or None. Cached with pYIN's readings, under a key of its own."""
    import soundfile as sf
    key, con = _pitch_key(path, f"yin2 {shift:.2f}" if shift else "yin1"), _pitch_db()
    if key is None:
        return None
    if con is not None:
        try:
            with _PITCH_LOCK:
                row = con.execute("SELECT midi FROM pitch WHERE key = ?", (key,)).fetchone()
            if row is not None:
                return row[0]
        except sqlite3.Error:
            pass
    try:
        with sf.SoundFile(path) as f:
            midi = played_pitch.pitch(f.read(frames=int(f.samplerate * 4), always_2d=True), f.samplerate * 2 ** (shift / 12))
    except Exception:               # (unreadable, or a rate too low for the reading: no opinion)
        return None
    _pitch_write(key, midi)
    return midi


def _second_opinion(idxs, rec):
    """A picked file tuned by its sound alone (Sononym's root or pYIN's) keeps its own pitch when a
    second reading, the one verify will take of the finished file, puts the tuned note nowhere near
    a C (played_pitch.pitch_level): a bell or a metal hit, whose partials give each tracker another
    note, has no one pitch to tune. Records `pitch_conflict`, the second reading. Returns how many."""
    n = 0
    for i in idxs:
        r = rec[i]
        if r.get("root_src") not in ("detect", "pyin") or r.get("retune") is None or r.get("loop_row") or not r.get("path"):
            continue
        # (at its own pitch, and as the tuned file plays: a rough or short sound can have a steady pitch at one only)
        own, tuned = _second_reading(r["path"]), _second_reading(r["path"], r["retune"])
        bad = [m for m in (own, None if tuned is None else round(tuned - r["retune"], 2)) if m is not None
               and played_pitch.pitch_level(played_pitch.pc_off(m + r["retune"]), True) == "FAIL"]
        if not bad:
            continue
        midi = bad[0]
        r["retune"], r["root_src"], r["pitch_conflict"], r["no_one_pitch"] = None, None, midi, True
        r.pop("renote", None)
        n += 1
    return n


def _fill_roots(category, idxs, rec, roots=None):
    """A picked tonal one-shot with no root yet (no note in its name, nothing Sononym was
    sure of) is retuned by a clear pYIN pitch, within the category's cap, smallest shift
    first; never onto a C another note of its set already plays here (names that state
    their notes, or bare numbers that track the picks' roots, as _one_per_retune_target, a
    file with no root of its own read at the pitch heard here: that note
    keeps its pitch). Returns how many."""
    if category not in RETUNE_CATS:
        return 0
    heard = {}
    for i in idxs:
        r = rec[i]
        if r.get("retune") is not None or r.get("pitch_conflict") or r.get("name_pc") is not None \
                or r.get("loop_row") or not r.get("path") \
                or _name_multi_note(os.path.basename(r["path"])):
            continue
        heard[i] = _detect_pitch(r["path"])
    # (a file with no root of its own is read at the pitch heard here)
    implied: dict = {}
    numbered = _id.number_sets(_number_items([(rec[i]["path"], heard.get(i) if (nr := _number_root(rec[i])) is None
                                               else nr) for i in idxs if rec[i].get("path")], roots), notes=implied)

    def _set(path):
        return _id.set_key(path) if _states_note(path) else numbered.get(path)
    taken = {(_set(rec[i]["path"]), int(round(p / 12))) for i in idxs
             if rec[i].get("retune") is not None and rec[i].get("path") and _set(rec[i]["path"]) is not None
             and (p := _played_note(rec[i])) is not None}
    cand = []
    for i, midi in heard.items():
        r = rec[i]
        name = os.path.basename(r["path"])
        if midi is None:
            continue
        n = implied.get(r["path"])
        if n is not None and _pitches_agree(midi, n):
            midi += 12 * round((n - midi) / 12)     # pYIN an octave off: the octave its number names
        rt, _src = _retune_shift(category, name, midi, detect=True)
        if rt is not None:
            cand.append((abs(rt), r["path"], i, rt, midi))
    n = 0
    for _a, path, i, rt, midi in sorted(cand):
        c = (_set(path), int(round((midi + rt) / 12)))
        if c[0] is not None:
            if c in taken:
                continue                # its set plays this C already: this note keeps its pitch
            taken.add(c)
        rec[i]["retune"], rec[i]["root_src"], rec[i]["root_midi"] = rt, "pyin", midi
        n += 1
    return n

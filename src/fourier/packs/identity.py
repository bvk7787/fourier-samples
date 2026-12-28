"""What counts as "the same sound", in four tiers with one meaning wherever the build asks
(docs/curation.md, "Identity"):

- **recording**: the same audio. A file's bytes (its hash), or curate.copies._same_recording's
  correlation over the start of the sound. Never asked of synthetic single cycles (a waves
  category, `comparable`): a sine and a triangle cycle correlate at 0.99.
- **edition**: one recording released more than once (`editions`): a .wav and an .aif of one
  name, mono and stereo or 16- and 24-bit twin folders, a raw take and its processed edition
  (a last name word EDITION_SUFFIX_RE matches: "_Cleanup", "_Dirty", "-Clean", "-Tube"), and
  a compilation's re-release under another pack of its vendor, and a stereo sound's two
  channels as mono files ("Qzv Keys L C3" / "R C3"). The names decide, with lengths within
  EDITION_DUR_TOL.
- **set**: a multisample set, one instrument or patch in one source folder whose names differ
  only by note, velocity or round robin (`set_key`). A bare number is a note only when the
  numbers track the measured pitch (`number_sets`, NUMBER_NOTE_TOL).
- **series**: a numbered batch ("Qzk 01".."Qzk 24", "106_QZ", "Hinge07"), never a set.

The set cap outside the drum categories also binds one named patch's numbered takes and
variant letters ("Drop A 01".."Drop C 09", `patch_key`); in the drum categories
(SIBLING_SETS_ONLY) only sets. Twins of one note and velocity that differ only by their round
robin ("rr2", or a bare number right after a velocity in a name stating a note: "Qzv_C2_v3_2"),
or that an SFZ map beside them plays as one key's round robins (`sfz_round_robins`), are one
sound (`rr_key`), and so are a kit's two takes of one drum (`take_name`).
"""
from __future__ import annotations

import os
import re
from bisect import bisect_left, bisect_right
from collections import defaultdict
from functools import lru_cache

import numpy as np

from .patches import DYNAMIC, VELOCITY, own_sounds
from .curate_config import EDITION_DUR_TOL, EDITION_SUFFIX_RE, NUMBER_NOTE_TOL, NUMBER_SET_MAJORITY, SIBLING_SETS_ONLY

_VEL = re.compile(rf"^(?:{VELOCITY})$")
_DYN = re.compile(rf"^(?:{DYNAMIC})$")
_RR = re.compile(r"^rr\d+$")
_CHANNEL = re.compile(r"^(?:l|r|left|right)$")    # a mono file's channel of a stereo sound, as its own token
_TAKE = re.compile(r"^take\d+$")
_NUM = re.compile(r"^\d+$")
_LETTER = re.compile(r"^[a-z]$")
_MIC = re.compile(r"^\+")                  # a mic perspective after the drum ("+OH", "+Room")
_SPLIT = re.compile(r"[\s_\-]+")


def _C():
    from . import curate
    return curate


_PART_RE = re.compile(r"\(\s*\d{1,2}\s*\)?$")


def _clean(seg):
    """A folder or pack name without its edition words ("Pack (WAV mono)" -> "pack"; a download
    part's number in the edition's brackets too: "Pack (WAV stereo 1)" -> "pack")."""
    got = _C()._EDITION_RE.sub("", seg or "").strip(" -_")
    if got != (seg or "").strip(" -_"):
        got = _PART_RE.sub("", got)
    return got.strip(" -_()").lower()


def _where(path):
    """(vendor, pack, folder) of a source, each without edition words: under the library its
    first folder, first two folders and whole folder; elsewhere the folder for all three."""
    from ..places import in_library, library_rel
    if not in_library(path):
        f = "/".join(s for s in map(_clean, os.path.dirname(path or "").split("/")) if s)
        return f, f, f
    segs = [s for s in map(_clean, library_rel(path).split("/")[:-1]) if s] or [""]
    return segs[0], "/".join(segs[:2]), "/".join(segs)


def vendor_of(path):
    """`_where`'s vendor alone, without cleaning the folders under it."""
    from ..places import in_library, library_rel
    if not in_library(path):
        return _where(path)[0]
    return next((s for s in map(_clean, library_rel(path).split("/")[:-1]) if s), "")


def _generic(words):
    """True when the words left of a name can't name a patch on their own (one generic or
    short word: "Kick", "Pad", "Dim"), as curate.notes._sibling_key has it."""
    return len(words) < 2 and (not words or len(words[0]) < 4 or words[0] in _C()._SIB_GENERIC)


def _parts(path):
    """curate.notes._sib_tokens's tokens of a name (notes marked) less a last processing word, and
    which of them state a velocity (a dynamics word after the first: "MP_Kick" is a prefix)."""
    toks, note = _C()._sib_tokens(path)
    if len(toks) > 1 and EDITION_SUFFIX_RE.match(toks[-1]):
        toks, note = toks[:-1], note[:-1]
    vel = [bool(_VEL.match(t)) and not (i == 0 and _DYN.match(t)) for i, t in enumerate(toks)]
    return toks, note, vel


# --- recording -------------------------------------------------------------------------------

def comparable(kind):
    """Whether a category of this kind is compared as audio for copies: never synthetic
    single cycles (two different waveforms correlate at 0.99)."""
    return kind != "waves"


# --- edition ---------------------------------------------------------------------------------

def _edition_tokens(path):
    """(name tokens without edition words, the processing word that ended the name or "")."""
    stem = os.path.splitext(os.path.basename(path or ""))[0]
    toks = [t for t in re.split(r"[^a-z0-9#+]+", _C()._EDITION_RE.sub(" ", stem).lower()) if t]
    if len(toks) > 1 and EDITION_SUFFIX_RE.match(toks[-1]):
        return toks[:-1], toks[-1]
    return toks, ""


def edition_name(path):
    """A file's name without its extension, edition words, a last processing word or a channel
    ("Hit 87 Cleanup.wav", "Hit 87.aif" -> "hit 87"; "Keys L C3" -> "keys c3")."""
    return " ".join(t for t in _edition_tokens(path)[0] if not _CHANNEL.match(t))


def edition_key(path):
    """(vendor, edition_name): what two editions of one recording share (`editions` decides)."""
    return _where(path)[0], edition_name(path)


def _named(toks):
    """A name that tells one recording from another: a number in it, or a word that names
    something ("Hit 87", "Slap"; never "Kick" alone)."""
    words = [t for t in toks if not t.isdigit()]
    return len(words) < len(toks) or not _generic(words)


def _channel_twins(ta, tb):
    """True when two names' tokens differ only by a standalone channel token, left in one and
    right in the other ("keys l c3" / "keys r c3"; "left" / "right")."""
    diff = [(x, y) for x, y in zip(ta, tb) if x != y] if len(ta) == len(tb) else []
    return len(diff) == 1 and all(_CHANNEL.match(t) for t in diff[0]) and diff[0][0][0] != diff[0][1][0]


def editions(a, b, dur_a=None, dur_b=None):
    """True when sources a and b are two editions of one recording by their names, in one
    pack: a processed edition (names that differ by a last processing word: "Hit 87" and
    "Hit 87 Cleanup", trimmed differently), or one name in folders that differ only by edition
    words (a .wav and an .aif side by side, mono/stereo or 16/24-bit twin folders) with
    lengths within EDITION_DUR_TOL (when both are known); across two packs of one vendor, one
    distinctive name of one length (a compilation's re-release). A stereo sound's two channels
    as mono files are two editions too: names that differ only by a standalone L / R (Left /
    Right) token, in one folder, stating a note (a multisample's; a drum's or a loop's L / R
    may be a hand or another part), whatever their lengths (each channel is trimmed at its own
    silence). One name in two folders of a pack ("808/Kick 01", "909/Kick 01") is two
    recordings."""
    if a == b:
        return False
    (ta, sa), (tb, sb) = _edition_tokens(a), _edition_tokens(b)
    channels = ta != tb and _channel_twins(ta, tb)
    if not ta or (ta != tb and not channels) or not _named(ta):
        return False
    (va, pa, fa), (vb, pb, fb) = _where(a), _where(b)
    if va != vb:
        return False
    if channels:
        return fa == fb and sa == sb and _C()._states_note(a)
    if pa == pb and sa != sb:
        return True
    if dur_a and dur_b and abs(dur_a - dur_b) > EDITION_DUR_TOL * max(dur_a, dur_b):
        return False
    if pa == pb:
        return fa == fb
    return len([t for t in ta if not t.isdigit()]) >= 2


def edition_pairs(paths, durs=None):
    """[(i, j)] index pairs (i < j) of paths that are editions of one recording (`editions`);
    durs: their lengths in seconds (None where unknown)."""
    durs = durs or [None] * len(paths)
    by = defaultdict(list)
    for i, p in enumerate(paths):
        k = edition_key(p)
        if k[1]:
            by[k].append(i)
    out = []
    for idx in by.values():
        for x, i in enumerate(idx):
            for j in idx[x + 1:]:
                if editions(paths[i], paths[j], durs[i], durs[j]):
                    out.append((min(i, j), max(i, j)))
    return sorted(out)


# --- set and series --------------------------------------------------------------------------

def set_key(path):
    """(source folder, name) of a multisample set whose names state a note, a velocity or a
    round robin ("Qzv Pad C3 v2", "Qzv Pad E3 v1"); numbers, takes and a processing word aside.
    None for a name that states none of them (a series, or a set `number_sets` may find), and in a pack
    whose every file is its own sound (PATCH_NAMING's "each")."""
    if own_sounds(path):
        return None
    toks, note, vel = _parts(path)
    if not any(n or v or _RR.match(t) for t, n, v in zip(toks, note, vel)):
        return None
    words = [t for t, n, v in zip(toks, note, vel)
             if not (n or v or _RR.match(t) or _TAKE.match(t) or _NUM.match(t))]
    return (_where(path)[2], " ".join(words)) if words else None


def _number_key(path):
    """((source folder, name), numbers) of a patch named with bare numbers and no note
    ("Qzv Lead 059", "Qzv-Lead-40-90"), else None."""
    if own_sounds(path):
        return None
    toks, note, vel = _parts(path)
    if any(note) or any(vel) or any(_RR.match(t) for t in toks):
        return None
    nums = tuple(int(t) for t in toks if _NUM.match(t))
    words = [t for t in toks if not _NUM.match(t) and not _TAKE.match(t)]
    if not nums or _generic(words):
        return None
    return (_where(path)[2], " ".join(words)), nums


def _near12(a, b):
    """Two offsets in semitones agree within NUMBER_NOTE_TOL, octaves aside."""
    d = abs(a - b) % 12
    return min(d, 12 - d) <= NUMBER_NOTE_TOL


def number_sets(items, notes=None):
    """{path: set key} of the files named by a patch and bare numbers whose numbers are notes:
    in one source folder, for one of the name's numbers, each file's measured root less that
    number agrees within NUMBER_NOTE_TOL semitones across at least three numbers (0-127), and
    octaves aside across at least NUMBER_SET_MAJORITY of the rooted numbers (one reading per
    number, the median of the readings most of its files agree on: a number's editions and
    velocities are one vote, and a number whose files split is none) ("Qzv Lead
    059" / "061" / "062" rooted at 58.8, 60.8, 61.8). A reading off by an octave, or a file the pack
    numbered a note off, doesn't unmake the set; numbers that agree only octaves aside
    ("02" / "06" / "10" at 67, 71 and 63) don't make one. Numbers that don't track the pitch are takes,
    a series ("Qzv Lead 01" / "02" both at C3). items: [(path, root midi or None)]. notes, a
    dict, gets each member's note as its number names it (the number plus the set's offset):
    the octave a pitch reading an octave off belongs in."""
    groups = defaultdict(list)
    for path, root in items:
        nk = _number_key(path)
        if nk is not None:
            groups[(nk[0], len(nk[1]))].append((path, nk[1], root))
    out = {}
    for (key, n), members in groups.items():
        rooted = [(nums, float(r)) for _p, nums, r in members if r is not None]
        for pos in range(n):
            if len({nums[pos] for nums, _r in rooted}) < 3 or max(nums[pos] for nums, _r in rooted) > 127:
                continue        # (two numbers may agree with two roots by chance)
            # one reading per number (its files' median: a number's editions, velocities and
            # takes are one vote)
            per = defaultdict(list)
            for nums, r in rooted:
                per[nums[pos]].append(r)
            # (a number's vote is the median of the readings most of its files agree on, octaves
            # aside: a velocity layer read a semitone off doesn't void it, while a number whose
            # files split, two sounds under one number, casts none)
            steady, off = {}, []
            for num, rs in per.items():
                best_r = max(rs, key=lambda c: sum(_near12(r, c) for r in rs))
                agree_r = [r for r in rs if _near12(r, best_r)]
                steady[num] = 2 * len(agree_r) > len(rs)
                off.append(float(np.median(agree_r)) - num)
            srt = sorted(o for o, num in zip(off, per) if steady[num])
            if not srt:
                continue
            best = max(srt, key=lambda c: bisect_right(srt, c + NUMBER_NOTE_TOL) - bisect_left(srt, c - NUMBER_NOTE_TOL))
            exact = [o for o, num in zip(off, per) if steady[num] and abs(o - best) <= NUMBER_NOTE_TOL]
            agree = [o for o, num in zip(off, per) if steady[num] and _near12(o, best)]   # (an octave off agrees)
            if len(exact) >= 3 and len(agree) >= NUMBER_SET_MAJORITY * len(off):
                out.update({p: key for p, _n, _r in members})
                if notes is not None:       # the note each number names (its number plus the offset)
                    notes.update({p: nums[pos] + best for p, nums, _r in members})
                break
    return out


def set_keys(items):
    """{path: set key} for these (path, root midi or None): a name's note, velocity or round
    robin (set_key), else numbers that track the pitch (number_sets); None for the rest."""
    items = list(items)
    nums = number_sets(items)
    return {p: set_key(p) or nums.get(p) for p, _r in items}


def patch_key(path):
    """(source folder, patch name) of a set, or of one named patch's numbered takes and variant
    letters ("Qzv Drop A 01" .. "Qzv Drop C 09": "qzv drop"); None for a series of generic hits
    ("Kick 01", "106_QZ") and names glued to a number ("Hinge07": each its own patch)."""
    k = set_key(path)
    if k is not None or own_sounds(path):
        return k
    toks, _note, vel = _parts(path)
    words = []
    for i, t in enumerate(toks):
        if _NUM.match(t) or vel[i] or _TAKE.match(t) or _RR.match(t):
            continue
        if _LETTER.match(t) and i + 1 < len(toks) and _NUM.match(toks[i + 1]) and len(words) >= 2:
            continue      # a variant letter after a described patch, before its take ("Qzv Drop B 03";
            #               "Qzv B 57" is a bank and a preset)
        words.append(t)
    # one word and a number is a patch when the word names one ("Frobnik 47"), not a generic
    # word ("Kick 01", "Pad 3")
    if not words or len(words) < 2 and (_generic(words) or not any(_NUM.match(t) for t in toks)):
        return None
    return _where(path)[2], " ".join(words)


def cap_key(path, category, numbered=None):
    """The group the set cap counts a file in: a set (set_key, or numbered's: a number_sets
    result) in the drum categories (SIBLING_SETS_ONLY), where a pack's numbered hits are a
    series; elsewhere also one named patch's takes (patch_key)."""
    if category in SIBLING_SETS_ONLY:
        return set_key(path) or (numbered or {}).get(path)
    return patch_key(path)


# --- round robins and kit takes ------------------------------------------------------------------

def _bare_rr(path, toks):
    """True when toks (a name's, split) end with a bare round robin: a number right after a
    velocity, in a name stating a note and no "rrN" ("Qzv_C2_v3_2"; a name without a note,
    "Qzv Lead v2 01", may number a version's patches)."""
    if len(toks) < 3 or not _NUM.match(toks[-1]) or any(_RR.match(t) for t in toks):
        return False
    st, note, vel = _parts(path)
    return len(st) >= 3 and st[-1] == toks[-1] and vel[-2] and any(note[:-2])


def rr_key(path):
    """(source folder, name less its round robin) of a file whose name numbers a round robin
    ("Qzv_C2_v3_rr2", or bare after a velocity: "Qzv_C2_v3_2"): its twins of the same note
    and velocity share it. Else the round robin an SFZ map beside it states (sfz_round_robins:
    "<drum>41" to "<drum>45" as one key's random takes). None otherwise."""
    stem = os.path.splitext(os.path.basename(path or ""))[0].lower()
    toks = [t for t in _SPLIT.split(stem) if t]
    rest = toks[:-1] if _bare_rr(path, toks) else [t for t in toks if not _RR.match(t)]
    if len(rest) == len(toks) or not rest:
        got = sfz_round_robins(path)
        return got[0] if got else None
    return _where(path)[2], " ".join(rest)


def rr_number(path):
    """A name's round robin number, else its place in an SFZ map's round robin (0: none)."""
    stem = os.path.splitext(os.path.basename(path or ""))[0].lower()
    toks = [t for t in _SPLIT.split(stem) if t]
    if _bare_rr(path, toks):
        return int(toks[-1])
    got = next((int(t[2:]) for t in toks if _RR.match(t)), None)
    if got is not None:
        return got
    sfz = sfz_round_robins(path)
    return sfz[1] if sfz else 0


# --- SFZ maps beside the samples ------------------------------------------------------------------
# An SFZ instrument file names its samples (sample=) in regions; regions of one key range and
# velocity range told apart by lorand/hirand (random) or seq_position (in turn) are round robins.
# Regions a controller, keyswitch, channel or trigger selects apart (a hat's closed and open
# takes on one key by CC4, a snare's center and rim by keyswitch) are other sounds, and a
# release-trigger region is a release take, not a round robin of the note.
_SFZ_HEADER = re.compile(r"<(\w+)>")
_SFZ_SELECTOR = re.compile(r"^(?:(?:lo|hi)(?:chan|bend|prog|bpm|timer|chanaft|polyaft|(?:hd|real)?cc\d+)"
                           r"|sw_(?:last|lokey|hikey|down|up|previous|vel|lolast|hilast)|trigger)$")
_SFZ_OPCODE = re.compile(r"(\w+)=(.*?)(?=\s+\w+=|\s*$)")


def _sfz_sections(text):
    """[(header, {opcode: value})] of an SFZ file's text, comments out."""
    text = re.sub(r"//[^\n]*", "", text)
    out, cur = [], None
    pos = 0
    for m in list(_SFZ_HEADER.finditer(text)) + [None]:
        chunk = text[pos:m.start() if m else len(text)]
        if cur is not None:
            ops = {}
            for line in chunk.splitlines():
                for k, v in _SFZ_OPCODE.findall(line.strip()):
                    ops[k.lower()] = v.strip()
            out.append((cur, ops))
        if m is None:
            break
        cur, pos = m.group(1).lower(), m.end()
    return out


def _sfz_rr(sfz_path):
    """{absolute sample path: (key, place)} for the round robins one SFZ file maps: the key
    is the file and the samples of one round robin, the place the take's order in it."""
    try:
        with open(sfz_path, encoding="utf-8", errors="replace") as f:
            text = f.read(1 << 20)
    except OSError:
        return {}
    base = os.path.dirname(sfz_path)
    glob, group, default_path = {}, {}, ""
    buckets = defaultdict(list)
    for head, ops in _sfz_sections(text):
        if head == "control":
            default_path = ops.get("default_path", default_path)
        elif head in ("global", "master"):
            glob, group = {**glob, **ops}, {}
        elif head == "group":
            group = {**glob, **ops}
        elif head == "region":
            r = {**group, **ops}
            smp = r.get("sample")
            if not smp or r.get("trigger", "").lower() in ("release", "release_key"):
                continue
            if "lorand" in r or "hirand" in r:
                order = float(r.get("lorand", 0) or 0)
            elif "seq_position" in r:
                order = float(r.get("seq_position", 0) or 0)
            else:
                continue
            key = r.get("key")
            keys = (key, key) if key else (r.get("lokey"), r.get("hikey"))
            where = (keys, r.get("lovel"), r.get("hivel"), r.get("seq_length"),
                     tuple(sorted((k, v) for k, v in r.items() if _SFZ_SELECTOR.match(k))))
            full = os.path.normpath(os.path.join(base, default_path, smp.replace("\\", "/")))
            buckets[where].append((order, full))
    out = {}
    for regions in buckets.values():
        files = sorted({f for _o, f in regions})
        if len(files) < 2:
            continue
        key = ("sfz", os.path.normpath(sfz_path), tuple(files))
        for place, (_o, f) in enumerate(sorted(regions), start=1):
            out.setdefault(f, (key, place))
    return out


@lru_cache(maxsize=16384)
def _sfz_maps(folder):
    """{absolute sample path: (key, place)} from the SFZ files in a folder ({} for none). Read
    once a run (a build doesn't see a map change under it)."""
    try:
        names = sorted(n for n in os.listdir(folder) if n.lower().endswith(".sfz"))
    except OSError:
        return {}
    if not names:
        return {}
    from .. import platforms
    got: dict = {}
    for n in names:
        p = os.path.join(folder, n)
        if os.path.isfile(p) and not platforms.cloud_only(p):     # never starts a download
            for f, v in _sfz_rr(p).items():
                got.setdefault(f, v)
    return got


def sfz_round_robins(path):
    """(key, place) of a sample an SFZ map in its folder or the one above names as a round
    robin (_sfz_rr), else None."""
    if not path:
        return None
    full = os.path.normpath(os.path.abspath(path))
    here = os.path.dirname(full)
    for folder in (here, os.path.dirname(here)):
        got = _sfz_maps(folder).get(full)
        if got:
            return got
    return None


def take_name(stem):
    """The drum a kit candidate's name (its take number already off) is a take of: without a
    mic perspective ("+OH"), a processing word, and a variant letter with the articulation
    before it ("Qzv Tom Brush A +OH" and "Qzv Tom Stick A" are one tom)."""
    toks = [t for t in _SPLIT.split(stem.lower()) if t and not _MIC.match(t)]
    if len(toks) > 1 and EDITION_SUFFIX_RE.match(toks[-1]):
        toks = toks[:-1]
    if len(toks) > 2 and _LETTER.match(toks[-1]):
        toks = toks[:-2]
    return " ".join(toks)


# --- rating reach ---------------------------------------------------------------------------------

class Reach:
    """What ratings cover beyond their own files. drops: the sources rated Drop; misfiled:
    {source: category}; drop_cats: {source: the category a Drop was rated in}; scopes:
    {source: "set"} for a rating given with `--set` (`fourier review rate`, or a `scope` column
    in `review import`), which widens it to the file's set or described patch (patch_key: "I
    don't want this instrument"). facts: {source: (file hash, seconds)} of the rated files;
    members: {path: set key} of the files in the rated files' folders, read with their roots
    (set_keys), so numbers that track the pitch count; a path missing from it is keyed by its
    name (set_key). copies: {file hash: [rated sources]}, the hashes of the library's editions
    of the rated files (curate.reach._rated_facts).

    - A rating covers its file's recording (the same bytes) and every edition of it, and the
      byte copies of those editions under any name (the same recording; an edition of such a
      copy by its own name is not).
    - A Drop is note-level (never its set's other notes; `refill_of` keeps them from taking the
      dropped note's slot); a set-wide one covers the set or patch.
    - A Misfiled covers its multisample set (the set tier) in the rated category; a set-wide one,
      its described patch's takes too. An automatic detection (file_only: `fourier review
      misfiles`, not a rating) covers its recording and editions only."""

    def __init__(self, drops=(), misfiled=None, facts=None, members=None, drop_cats=None, scopes=None,
                 file_only=(), copies=None):
        self.drops, self.misf = set(drops), dict(misfiled or {})
        self.file_only = set(file_only)       # Misfiled by an automatic detection: no set tier
        self.facts, self.members = dict(facts or {}), dict(members or {})
        scopes = scopes or {}
        self.hashes: dict = defaultdict(list)
        self.by_ed: dict = defaultdict(list)
        for src in sorted(self.drops | set(self.misf)):
            h = self.facts.get(src, (None, None))[0]
            if h:
                self.hashes[h].append(src)
            k = edition_key(src)
            if k[1]:
                self.by_ed[k].append(src)
        rated = self.drops | set(self.misf)
        for h, srcs in sorted((copies or {}).items()):
            self.hashes[h] += [s for s in sorted(set(srcs)) if s in rated and s not in self.hashes[h]]
        self.drop_sets: dict = {}
        for src, cat in sorted((drop_cats or {}).items()):
            k = self.set_of(src)
            if k is not None and src in self.drops:
                self.drop_sets.setdefault((k, cat), src)
        self.scoped: dict = defaultdict(list)
        self.misf_scoped: dict = defaultdict(set)
        self.misf_sets: dict = defaultdict(set)
        for src in sorted(self.drops):
            if scopes.get(src) == "set" and patch_key(src) is not None:
                self.scoped[patch_key(src)].append(src)
        for src, cat in self.misf.items():
            k = self.set_of(src)
            if k is not None and src not in self.file_only:
                self.misf_sets[k].add(cat)
            if scopes.get(src) == "set" and patch_key(src) is not None:
                self.misf_scoped[patch_key(src)].add(cat)

    def set_of(self, path):
        """A file's multisample set (members', else its name's)."""
        return self.members[path] if path in self.members else set_key(path)

    def _same(self, path, file_hash, dur, among):
        """The rated sources in `among` that hold path's recording: itself, its bytes, an edition."""
        out = [path] if path in among else []
        if file_hash:
            out += [s for s in self.hashes.get(file_hash, ()) if s in among and s not in out]
        k = edition_key(path)
        if k[1]:
            out += [s for s in self.by_ed.get(k, ()) if s in among and s not in out
                    and editions(path, s, dur, self.facts.get(s, (None, None))[1])]
        return out

    def dropped(self, path, file_hash=None, dur=None):
        """The rated Drop that covers this file (its own, its recording's, an edition's, or a
        set-wide one of its set or patch), else None."""
        got = self._same(path, file_hash, dur, self.drops)
        if got:
            return got[0]
        k = patch_key(path) if self.scoped else None
        return self.scoped[k][0] if k is not None and k in self.scoped else None

    def misfiled(self, path, file_hash=None, dur=None):
        """The categories a Misfiled rating keeps this file out of: its own, its recording's or
        an edition's, its multisample set's, and a set-wide one's of its patch."""
        cats = {self.misf[s] for s in self._same(path, file_hash, dur, self.misf)}
        k = self.set_of(path)
        if k is not None:
            cats |= self.misf_sets.get(k, set())
        if self.misf_scoped:
            cats |= self.misf_scoped.get(patch_key(path), set())
        return cats

    def refill_of(self, path, category):
        """The dropped note of path's multisample set rated in this category, else None: a
        dropped note's slot never refills from its own set."""
        k = self.set_of(path)
        return None if k is None else self.drop_sets.get((k, category))

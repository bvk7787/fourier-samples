"""The gate's listening step: which candidates are the kind their category says, and which file
speaks for each patch. It runs once the pool is settled and before its caps (gate._select_records),
and only when the library could teach the models it hears with (ear.py).

A drum hit and a melodic sound are chosen differently on purpose:

- Good drum hits are alike, so the ones the ear is surest of come first (DRUM_TIERS) and the doubtful
  only fill a category that would run short. A kick with another drum in it comes after them all.
- Good melodic sounds differ from each other, so nothing ranks them by how typical they sound. Only
  the wrong kind is turned away; then each patch gets one place (packs/patches.py), so a synth sampled
  at 60 keys isn't sixty chances, and basses and synths that move come before ones that sit still.

A folder that names one kind of sound (Bass, Chords, Percussion) is believed over the file's name,
Live's tag and the ear ("Keys/Guitar 04" is a keyboard's guitar patch); a vague one (FX, One Shots,
Kits) has no say. Your Keeps and 3s always pass, and every file turned away gets its reason.
"""
from __future__ import annotations

import hashlib
import os
import re
from collections import defaultdict

from ...places import library_rel
from ...taxonomy import KEYS_APART
from .. import patches
from ..scale import live_budgets
from ..curate_config import BUDGETS, CATEGORIES, CATEGORIES_OFF, FOLDER_MIN_FILES, ORGAN_NAME_RE, PACK_MOST, UNUSUAL_SHARE
from . import even, motion
from .ear import DRUM_KINDS
from .folders import is_shaker, NOT_FROM, STAB_MAX_S, folder_kind, named_fx
from .notes import _held, _stays, _tie

# the drum kinds a category holds, and the ear's surest and next-surest marks for it (toms: being
# surer said nothing about how good a tom is)
DRUMS = {"KICKS": ("kick",), "SNARES": ("snare", "rim"), "CLAPS": ("clap",), "HATS": ("hat",),
         "CYMBALS": ("cymbal",), "TOMS": ("tom",), "PERC": ("perc",)}
DRUM_TIERS, DRUM_TIERS_FOR = (0.9, 0.7, 0.5), {"TOMS": (0.5, 0.5, 0.5)}
DRUM_POOL = 3.0             # the candidates a drum category wants, in budgets, before doubtful ones stop coming in
STILL_POOL = 1.6            # ...and a bass or synth one, before the ones that sit still do
RUNS = ("SUB", "SYNTH")     # a long numbered run is one patch here (patches.RUN_MIN), worth RUN_FILES
RUN_FILES = 3
KEY_FAR = 5                 # semitones from its key a patch's earlier pick may be and keep its place
HEARD_MIN = 3               # ...and the fewest files of a patch whose notes are heard, for its numbers to be keys
_CHORDS = re.compile(r"(?<![sv]i)chords?|(?<![a-z])chrds?(?![a-z])", re.I)
KEYS_REACH = 12             # semitones from a key an added category's `parts` ask for
MOVING = ("SUB", "SYNTH")   # the ones that move come first
PATCHES = {"SUB": 36, "SYNTH": 60, "STABS": 60, "PADS": 60, "PIANO": 60, "ACOUSTIC": 60}    # the key to take a patch at
PATCH_RATED = ("SUB", "SYNTH", "PIANO", "ACOUSTIC")     # a Drop here is the patch's, whatever key you heard it at
HIT_MAX_S = 0.6             # an FX file shorter than this is a hit
SLACK = 0.1                 # how far past a mark a pick of the previous build may be, so that it stays when the
                            # library grows and what the ear learned shifts a little


def _w(words):
    return re.compile(rf"(?<![a-z])(?:{words})(?![a-z])", re.I)


_PAD, _STAB, _CHORD = _w("pads?"), _w("stabs?|stb"), _w("chords?|chrd")
_CHORD_NAME = re.compile(r"(?<![A-Za-z0-9])[A-G][#b]?(?:maj|min|m|dim|sus)[0-9b#]*(?![A-Za-z])")
_VOICE = re.compile(r"vox|vocal|vocod|voice|choir|" + _w("shout|sing|spoken|say|talk|vocs?|fem|female|male").pattern, re.I)
_AIR = re.compile(r"atmos|athmos|ambien|foley|field ?rec|drone|birds?(?![a-z])|" + _w("noise|wind|rain|train").pattern, re.I)
_OTHER = _w("synths?|strings?|lead|bass|organ|perc")
_TONE = _w("synths?|bass|sub|lead|saw|square|pulse|tri|sine|pluck|arp|keys?|organ|bells?|brass|strings?|pwm|osc|fm")
_BASS = re.compile(r"bass|reese|" + _w("sub|303|acid|808").pattern, re.I)
_DRUM = _w("perc|percussion|toms?|kicks?|bd|drums?|snares?|hats?|skin|sleigh bells?")
_LOOP = _w("loops?|lp[0-9]*")
_NOISES = _w("impact|glitch.*|noise.*|clicks?|zaps?|sfx|fx|rising|riser|laser")
_NOT_BASS = _w("strings?|str|strs|orch|choir|bells?|clav|keys|organ|flute|sax|horns?|trumpet|brass|violin|cello|piano"
               "|chords?|stabs?|leads?|hits?|conga|bongo")
_NOT_SYNTH = _w("chords?|chrd|stabs?|choir|voices?|bass|sub")
_IN_CHORD = re.compile(r"[a-z]chords?(?![a-z])", re.I)         # a chord glued into a word ("Zorblchord3")...
_INSTRUMENT_CHORD = re.compile(r"(?:psi|avi|vi|omni|mono)chords?(?![a-z])", re.I)   # ...and the instruments spelled so
_PHRASE = re.compile(r"[0-9][ -]?bpm(?![a-z])|(?<![a-z])bpm ?[0-9]|" + _w("arpeggi[a-z]*|arps?(?![ -]?(?:2[56]00|omni|odyssey|axxe|solina))[0-9]*|patt?(?:erns?)?[0-9]*|licks?[0-9]*|chops?[0-9]*|riffs?[0-9]*").pattern, re.I)
_TRACKER_NOTE = re.compile(r"(?<![A-Za-z0-9])[A-G][-#]0?[0-9](?![0-9])")     # "C-03", as a tracker writes it
_SHAKEN = _w("shakers?|cabasa|tamb(?:ourines?)?[0-9]*|tambourines?[0-9]*|tamborines?[0-9]*|cowbells?|maracas?")
_KEYBOARD = _w(".*pianos?|pianet|pno|grand|upright|rhodes|wurli|wurly|wurlitzer")
_NOT_KEYBOARD = _w("bells?|gongs?|percussions?|scratch|thud|bass|pluck|stack|pad|zaps?|effects|toy|thumb")
_ORGAN = re.compile(ORGAN_NAME_RE.pattern + r"|clav|harpsi", re.I)
_NOT_ORGAN = _w("pad|drum|bass|fx|lick|staccato|scrape")

# Live's tags
_SYNTH_TAGS = {"Lead", "Synth Keys", "Synth Plucked", "Synth Brass", "Synth Mallets", "Synth Woodwind", "Bell",
               "Bell Chromatic", "Organ", "Electronic", "Electric Piano", "Chime", "Misc Mallets", "Synth Bass", "Triangle"}
_PAD_TAGS = {"Pad", "Synth Strings", "Organ", "Choir", "Misc Strings", "Synth Keys"}
_AIR_TAGS = {"Atmosphere", "Field & Foley", "Sound FX", "Noise", "Electronic"}
_PIANO_TAGS = {"Piano", "Electric Piano"}
_KEYS_TAGS = _PIANO_TAGS | {"Organ", "Clav"}

def spoken(path) -> str:
    """A file's name as words: "FatBass_C2" -> "Fat Bass C2"."""
    return re.sub(r"([a-z])([A-Z])", r"\1 \2", os.path.splitext(os.path.basename(path or ""))[0].replace("_", " "))


def draw(rel) -> str:
    """A fixed draw: what it picks doesn't move when other files come or go."""
    return hashlib.md5(rel.encode("utf-8", "surrogatepass")).hexdigest()


class _NoEar:
    """For a category that is only taken patch by patch."""

    def drum(self, _row):
        return {}

    tone = drum


class _Sound:
    """One candidate, as the rules read it."""

    def __init__(self, d, ear):
        self.d, self.rel = d, library_rel(d["path"] or "")
        self.name, self.folder = spoken(self.rel), folder_kind(self.rel)
        self.tags, self.dur = set(d.get("ab") or ()), d.get("dur")
        self.drum, self.tone = ear.drum(d["row"]), ear.tone(d["row"])
        self.slack = SLACK if d.get("incumbent") else 0.0

    def p(self, *kinds) -> float:
        return sum(self.tone.get(k, 0.0) for k in kinds)

    def over(self, mark, *kinds) -> bool:
        return self.p(*kinds) >= mark - self.slack

    def under(self, mark, *kinds) -> bool:
        return self.p(*kinds) < mark + self.slack

    def like_a_drum(self) -> float:
        return sum(self.drum.get(k, 0.0) for k in DRUM_KINDS)

    def heard(self) -> str:
        """What it sounds most like, for the why log."""
        got = self.drum if self.like_a_drum() >= 0.6 else self.tone
        return max(sorted(got), key=lambda k: got[k])


def _is_bass(s) -> bool:
    if _VOICE.search(s.name) or _PAD.search(s.name) or _AIR.search(s.name):
        return False
    if _DRUM.search(s.name) or _LOOP.search(s.name):
        return False
    if _BASS.search(s.name):
        return s.under(0.8, "fx", "atmos")
    if _NOT_BASS.search(s.name) or _NOISES.search(s.name):
        return False
    return s.over(0.4 if s.folder == "bass" else 0.7, "bass")


def _is_synth(s) -> bool:
    if any(rx.search(s.name) for rx in (_VOICE, _PAD, _AIR, _DRUM, _LOOP, _NOISES, _NOT_SYNTH, _CHORD_NAME)):
        return False
    if _IN_CHORD.search(s.name) and not _INSTRUMENT_CHORD.search(s.name):
        return False
    if not s.tags & _SYNTH_TAGS or s.like_a_drum() >= 0.6 + s.slack:
        return False
    return (s.under(0.7 if _TONE.search(s.name) else 0.5, "fx", "atmos", "voice") and s.under(0.6, "pad")
            and s.under(0.7, "bass"))


def _is_stab(s) -> bool:
    if (s.dur or 0) > STAB_MAX_S or _PAD.search(s.name):
        return False
    if _STAB.search(s.name) or _CHORD.search(s.name):
        return True
    return not s.tags & {"Pad", "Atmosphere"} and s.over(0.35, "stab", "keys")


def _is_pad(s) -> bool:
    chord = s.folder == "chord" or bool(_CHORD.search(s.name))
    if chord and (s.dur or 0) <= STAB_MAX_S:
        return False
    named = bool(_PAD.search(s.name)) or chord
    if _VOICE.search(s.name) or ((_STAB.search(s.name) or _w("leads?").search(s.name)) and not _PAD.search(s.name)):
        return False
    if named:
        return True
    if _AIR.search(s.name) or s.tags & _AIR_TAGS:
        return False
    return bool(s.tags & _PAD_TAGS) and s.under(0.5, "wind") and s.under(0.6, "fx", "atmos") and s.under(0.5, "bass")


def _is_voice(s) -> bool:
    if _VOICE.search(s.name) and not _PAD.search(s.name) and not _AIR.search(s.name):
        return True
    return s.over(0.35, "voice") and not any(rx.search(s.name) for rx in (_PAD, _AIR, _STAB, _CHORD, _OTHER))


def _is_fx(s) -> bool:
    if named_fx(s.name):
        return True
    return (s.dur or 9.0) >= HIT_MAX_S and s.like_a_drum() < 0.7 + s.slack


def _is_blip(s) -> bool:
    return not re.search(r"e ?piano|clarinet|(?<![a-z])bass(?![a-z])", s.name, re.I)


_IS = {"SUB": _is_bass, "SYNTH": _is_synth, "STABS": _is_stab, "PADS": _is_pad, "VOX": _is_voice, "FX": _is_fx,
       "BLIPS": _is_blip}


def _is_keyboard(group) -> bool:
    """Whether a patch is a real keyboard: a piano, an electric piano, an organ or a clav. One
    answer for all its files, whose notes Live and the ear can hear differently."""
    s, n = group[0], len(group)

    def share(tags):
        return sum(bool(x.tags & tags) for x in group) / n
    keys, stab, wind = (sum(x.p(k) for x in group) / n for k in ("keys", "stab", "wind"))
    keys += max(x.slack for x in group)
    chords = s.folder in ("keyboard", "chord")
    if chords and stab > keys and not share(_PIANO_TAGS):
        return False                # a keyboard's chord that hits like a stab is one
    if _ORGAN.search(s.name):       # (a synth's "Organ 2" patch is a synth)
        if _NOT_ORGAN.search(s.name):
            return False
        return share(_KEYS_TAGS) >= 0.5 or keys >= 0.4 or (bool(ORGAN_NAME_RE.search(s.name)) and keys >= 0.2
                                                         and keys + wind >= 0.6) or (chords and keys + stab > 0.6)
    if _NOT_KEYBOARD.search(s.name):
        return False
    return share(_PIANO_TAGS) >= 0.5 or (bool(_KEYBOARD.search(s.name)) and (keys > 0.6 or (chords and keys + stab > 0.6)))


def _is_acoustic(group) -> bool:
    n = len(group)
    return sum(x.p("atmos", "fx", "voice") for x in group) / n < 0.6 + max(x.slack for x in group)


_PATCH_IS = {"PIANO": _is_keyboard, "ACOUSTIC": _is_acoustic}
LISTENS = {*DRUMS, *_IS, *_PATCH_IS}        # (the drum loops learn from your ratings: taste.py)


def listen(g) -> None:
    """Drops from the gate's pool (g.rec) what isn't its category's kind, then keeps one file a
    patch or the surest drum hits. Never below the category's minimum (g.floor)."""
    category = g.category
    if not g.ear if category in LISTENS else _patch_key(g) is None:
        _leave_out(g, _past_most(g, {d["id"] for d in g.rec if d.get("pin") or d.get("level") == "good"}, set()))
        return
    sounds = {d["id"]: _Sound(d, g.ear or _NoEar()) for d in g.rec}
    safe = {d["id"] for d in g.rec if d.get("pin") or d.get("level") == "good"}
    out: dict = {}              # sample id -> (reason, detail)
    if category in DRUMS:
        _surest(g, sounds, safe, out)
    else:
        if category in LISTENS:
            _right_kind(g, sounds, safe, out)
        if _patch_key(g) is not None:
            _one_a_patch(g, sounds, safe, out)
        if category in MOVING:
            _moving_first(g, sounds, safe, out)
    out.update(_past_most(g, safe, out))
    if category in DRUMS and getattr(g, "places", None):
        chosen = even.spread(category, [d for d in g.rec if d["id"] not in out], g.emb_n, lambda d: draw(sounds[d["id"]].rel),
                             g.places, [d for d in g.rec if d.get("tier", 0) < len(DRUM_TIERS)])
        for d in g.rec:
            if chosen and d.get("even") is None and d["id"] not in safe:
                if d.get("unusual"):
                    out.setdefault(d["id"], ("less_sure", None))
                elif d.get("again") is not None:        # (nor does a folder with room take it)
                    out.setdefault(d["id"], ("one_drum", d["again"]))
                elif d.get("shaken"):       # (a folder with room would take them past their share)
                    out.setdefault(d["id"], ("shakers_full", None))
    left = [d for d in g.rec if d["id"] not in out]
    short = g.floor - len(left)
    if short > 0:                                   # the best of what it turned away come back
        room = _pack_room(g, left)
        for d in sorted((d for d in g.rec if d["id"] in out),
                        key=lambda d: (out[d["id"]][0] == "another_drum", not d.get("incumbent"), _tie(d), draw(sounds[d["id"]].rel))):
            of = [k for k, (rx, _n) in enumerate(room) if rx.search(library_rel(d["path"]))]
            if short and all(room[k][1] > 0 for k in of):
                short -= 1
                del out[d["id"]]
                for k in of:
                    room[k][1] -= 1
    _leave_out(g, out)


def _leave_out(g, out) -> None:
    if not out:
        return
    for d in g.rec:
        if d["id"] in out:
            reason, detail = out[d["id"]]
            g.stats[reason] = g.stats.get(reason, 0) + 1
            if g.why is not None:
                g.why.setdefault(reason, {})[d["id"]] = detail
    g.rec = [d for d in g.rec if d["id"] not in out]


def _shares(category) -> list:
    """[(pack regex, files)]: what each pack of PACK_MOST may give this category: the number the rule sets for
    it, else its share by budget of what those leave, the places rounding leaves going to the largest
    remainders, so that the shares add up."""
    budgets = {**{c: _BUDGET for c in CATEGORIES if c not in CATEGORIES_OFF}, **live_budgets()}
    out = []
    for rx, files, *own in PACK_MOST:
        said = {c: n for c, n in (own[0] if own else {}).items() if c in budgets}       # (one that is off gives nothing)
        if category in said:
            out.append((re.compile(rx, re.I), said[category]))
            continue
        files -= sum(said.values())
        others = {c: b for c, b in budgets.items() if c not in said}
        every = sum(others.values()) or 1
        due = {c: files * b / every for c, b in others.items()}
        spare = files - sum(int(x) for x in due.values())
        first = sorted(due, key=lambda c: (int(due[c]) - due[c], c))[:spare]
        out.append((re.compile(rx, re.I), int(due.get(category, 0)) + (category in first)))
    return out


def _pack_room(g, left) -> list:
    """[[pack regex, files it may still give here]] of PACK_MOST's packs."""
    held = [library_rel(d["path"]) for d in left] if PACK_MOST else []
    return [[rx, most - sum(1 for p in held if rx.search(p))] for rx, most in (_shares(g.category) if PACK_MOST else ())]


def _past_most(g, safe, out) -> dict:
    """{sample id: (reason, the most)} of the files past what their pack may give here (PACK_MOST): this
    category's share of it by budget. The surest stay first, then the previous build's picks, spread by sound."""
    past: dict = {}
    if not PACK_MOST:
        return past
    from .gate import _spread_cap
    for rx, most in _shares(g.category):
        ds = [d for d in g.rec if d["id"] not in out and d["id"] not in past and rx.search(library_rel(d["path"]))]
        free = [d for d in ds if d["id"] not in safe]
        room = max(0, most - (len(ds) - len(free)))
        by = defaultdict(list)
        for d in sorted(free, key=lambda d: draw(library_rel(d["path"]))):
            by[d.get("tier", 0), not d.get("incumbent")].append(d)
        for _tier, some in sorted(by.items(), key=lambda x: x[0]):
            kept = {some[p]["id"] for p in _spread_cap(some, g.emb_n, room, ties=True)} if 0 < room < len(some) \
                else {d["id"] for d in some} if room else set()
            room -= len(kept)
            past.update({d["id"]: ("pack_most", most) for d in some if d["id"] not in kept})
    return past


def _patch_key(g) -> int | None:
    """The key to take each patch at, or None where every file counts: an added category sets its own."""
    return PATCHES.get(g.category, (getattr(g, "cfg", None) or {}).get("patch_key"))


_BUDGET = 200           # an added category's that sets none


def _budget(g) -> int:
    return int((getattr(g, "places", None) if g.category in DRUMS else 0) or g.cfg.get("budget") or BUDGETS.get(g.category, _BUDGET))


def _surest(g, sounds, safe, out) -> None:
    kinds, tiers = DRUMS[g.category], DRUM_TIERS_FOR.get(g.category, DRUM_TIERS)
    by = defaultdict(list)
    mixed = motion.with_another_drum([d["path"] for d in g.rec if d["id"] not in safe]) if g.category == "KICKS" else set()
    for d in g.rec:
        s = sounds[d["id"]]
        p = sum(s.drum.get(k, 0.0) for k in kinds)
        if g.category == "PERC" and is_shaker(s.name, s.rel):
            d["shaken"] = True                      # (they get a share of it at most: even.py)
        if g.category == "SNARES":                  # the ear tells a rim shot from a snare, whatever it's called
            d["band"] = "rim" if s.drum.get("rim", 0.0) > s.drum.get("snare", 0.0) else "snare"
        if g.category == "HATS" and _SHAKEN.search(s.name) and d["id"] not in safe:
            out[d["id"]], d["tier"] = ("sounds_like", "percussion"), len(tiers)
            continue
        # (a pick of the previous build stays while it's likelier than not)
        tier = 0 if d["id"] in safe or (s.slack and p >= tiers[-1] - s.slack) else next((i for i, t in enumerate(tiers) if p >= t), len(tiers))
        if s.slack and not tier and p < tiers[0] and UNUSUAL_SHARE.get(g.category) and not d.get("pin"):
            d["unusual"] = True     # (it holds one of their places: even.py)
        if d["path"] in mixed:      # (after every other, and a pick of the previous build too)
            tier, d["last"] = len(tiers) + 1, True
        by[tier].append((not d.get("incumbent"), _tie(d), draw(s.rel), d["id"], s))
    want, have = int(DRUM_POOL * _budget(g)), len(by[0])
    for tier in range(1, len(tiers) + 2):
        some = sorted(by[tier], key=lambda x: x[:4])
        room = max(0, want - have)
        have += min(room, len(some))
        for x in some:
            x[4].d["tier"] = tier
        for _new, _lean, _draw, sid, s in some[room:]:
            heard = s.heard()
            if getattr(g, "places", None) and UNUSUAL_SHARE.get(g.category) and tier < len(tiers) and heard in kinds:
                s.d["unusual"] = True           # (some of these have places of their own: even.py)
                continue
            out[sid] = ("another_drum", None) if tier > len(tiers) else ("less_sure", None) if heard in kinds else ("sounds_like", heard)


def _loops(sounds) -> set:
    """The ids of the sounds Live tags a loop that are one: the name says it's an arp, a pattern or a
    lick, or Sononym calls it a loop before a one-shot, no note is named and it plays as one
    (motion.looping). Live's tag alone also names long one-shots."""
    tagged = {sid: s for sid, s in sounds.items() if "Loop" in s.tags}
    out = {sid for sid, s in tagged.items() if _PHRASE.search(s.name)}
    maybe = {sid: s.d["path"] for sid, s in tagged.items() if sid not in out and s.d.get("loop_first")
             and patches.note(s.rel) is None and not _TRACKER_NOTE.search(s.name)}
    go = motion.looping(sorted(maybe.values()))
    return out | {sid for sid, p in maybe.items() if p in go}


def _right_kind(g, sounds, safe, out) -> None:
    category = g.category
    if category == "SYNTH":
        out.update({sid: ("a_loop", None) for sid in _loops(sounds) if sid not in safe})
    for sid, s in sounds.items():
        if sid in safe or sid in out:
            continue
        if s.folder in NOT_FROM.get(category, ()) and not (category == "FX" and named_fx(s.name)):
            out[sid] = ("folder_says", s.folder)
        elif category in _IS and not _IS[category](s):
            out[sid] = ("sounds_like", s.heard())


def _one_a_patch(g, sounds, safe, out) -> None:
    category, middle = g.category, _patch_key(g)
    dropped = {library_rel(p) for p in (g.drops or ())} if category in PATCH_RATED else set()
    rels = {sid: s.rel for sid, s in sounds.items()}
    of = patches.table(set(rels.values()) | dropped, runs=category in RUNS,
                       organs=_ORGAN if category == "PIANO" else None)
    bad = {of[r][0] for r in dropped if not of[r][0].endswith(patches.RUN)}
    groups = defaultdict(list)
    for d in g.rec:
        groups[of[rels[d["id"]]][0]].append(d)

    parts = _parts(g)
    of_part: dict = {}          # sample id -> the part its patch is of
    heard = {sid: n for ds in groups.values() for sid, n in _heard(category, ds, of, rels).items()}

    def key_of(d):
        return of[rels[d["id"]]][1] if of[rels[d["id"]]][1] is not None else heard.get(d["id"])

    def first(d, middle=middle):
        key = key_of(d)
        off = 99 if key is None else abs(key - middle) + (0 if key % 12 == 0 else 3)    # a C where there is one
        # (the previous build's pick, unless its key is known and far, and you don't like it as it is)
        far = abs(key - middle) > KEY_FAR if key is not None else not d.get("incumbent")
        return (d["id"] not in safe, d.get("level") == "fine", not _held(d),
                far, not d.get("incumbent"), off, _tie(d), draw(rels[d["id"]]))
    for patch, ds in sorted(groups.items()):
        ds = [d for d in ds if d["id"] not in out]
        # (previous picks you rated 4 or 3 yourself all stay, as when a rule comes to call their patches one)
        kept = [d for d in ds if d["id"] in safe or _held(d)]
        if not ds:
            continue
        if patch in bad and not kept:
            out.update({d["id"]: ("patch_dropped", None) for d in ds})
            continue
        whole = _PATCH_IS.get(category)
        if whole and not kept and not whole([sounds[d["id"]] for d in ds]):
            out.update({d["id"]: ("sounds_like", sounds[d["id"]].heard()) for d in ds})
            continue
        part = min((p for d in ds if (p := _part_of(parts, rels[d["id"]])) is not None), default=None)
        of_part.update({d["id"]: part for d in ds})
        keys = parts[part].get("keys") if part is not None else None
        if keys:
            kept = _at_keys(ds, kept, keys, lambda d: of[rels[d["id"]]][1], first)
            out.update({d["id"]: ("same_patch", kept[0]["id"]) for d in ds if not any(d is k for k in kept)})
            _hand_over(ds, kept, key_of)
            continue
        # (a long run's numbers are settings, worth a few files, unless the notes they play are its keys)
        notes = [heard[d["id"]] for d in ds if d["id"] in heard]
        keyed = notes and len(set(notes)) >= len(notes) / 2
        most = RUN_FILES if patch.endswith(patches.RUN) and category in RUNS and not keyed else 1
        ds = sorted(ds, key=first)
        for d in ds[max(most, len(kept)):]:
            out[d["id"]] = ("same_patch", ds[0]["id"])
        _hand_over(ds, ds[:max(most, len(kept))], key_of)
    _parts_full(g, parts, of_part, rels, safe, out)


def _hand_over(ds, kept, key_of) -> None:
    """A patch's better note takes the place of the previous pick it stands in for: without that a newcomer,
    it could lose the place to another patch, and a better note would cost the sound. A pick you rated 2 or 1
    has no place to hand on, and a note you rated so takes none."""
    gone = sorted((d for d in ds if _stays(d) and d.get("level") != "fine" and not any(d is k for k in kept)), key=lambda d: d["path"])
    for d in gone:
        new = [k for k in kept if not k.get("incumbent") and _tie(k) <= 0 and k.get("level") != "fine"]
        if new:
            to = min(new, key=lambda k: (abs((key_of(k) or 0) - (key_of(d) or 0)), k["path"]))
            to.update(incumbent=True, in_for=d["path"], prev_family=d.get("prev_family"))


def _at_keys(ds, kept, keys, key_of, first) -> list:
    """One file of a patch at each of the keys: those you keep, then for each key none of them is nearest to,
    the best of the files that are nearest to it, within KEYS_REACH of it and KEYS_APART from the others."""
    near = lambda d: min(range(len(keys)), key=lambda i: abs(key_of(d) - keys[i]))    # noqa: E731
    got = list(kept)
    known = [d for d in ds if key_of(d) is not None]
    had = {near(d) for d in known if d.get("incumbent")}
    for i, key in sorted(enumerate(keys), key=lambda x: x[0] not in had):     # (a previous pick before a newcomer)
        if any(key_of(k) is None or near(k) == i for k in got):       # (a kept file with no key may be this one)
            continue
        fit = [d for d in known if near(d) == i and abs(key_of(d) - key) <= KEYS_REACH
               and all(abs(key_of(d) - key_of(k)) >= KEYS_APART for k in got)]
        if fit:
            got.append(min(fit, key=lambda d: first(d, key)))
    return got or [min(ds, key=lambda d: first(d, keys[0]))]


def _heard(category, ds, of, rels) -> dict:
    """{sample id: note} of a patch whose names state no key ("Zorbl 04"), from the notes its files play, where
    enough of them are sure to say what the numbers are. A chord has no one note."""
    if category == "STABS" or len(ds) < HEARD_MIN or any(of[rels[d["id"]]][1] is not None or _CHORDS.search(rels[d["id"]]) for d in ds):
        return {}
    got = {d["id"]: int(round(d["tune"])) for d in ds if d.get("tune") is not None}
    return got if len(got) >= max(HEARD_MIN, len(ds) / 2) else {}


def _parts(g) -> list:
    """An added category's `parts` ([{match, keys, most}]), the regexes compiled."""
    return [{**p, "match": re.compile(p["match"], re.I)} for p in (getattr(g, "cfg", None) or {}).get("parts") or ()]


def _part_of(parts, rel) -> int | None:
    """The place of the first part a file's library path matches."""
    return next((i for i, p in enumerate(parts) if p["match"].search(rel)), None)


def _parts_full(g, parts, of_part, rels, safe, out) -> None:
    """Leaves each part (`most`) the files that spread over its sounds, the ones you keep or rated 3 first."""
    if not any("most" in p for p in parts):
        return
    from .gate import _spread_cap
    by = defaultdict(list)
    for d in g.rec:
        i = of_part.get(d["id"]) if d["id"] not in out else None
        if i is not None and "most" in parts[i]:
            by[i].append(d)
    for i, ds in sorted(by.items()):
        free = sorted((d for d in ds if d["id"] not in safe), key=lambda d: draw(rels[d["id"]]))
        room = max(0, parts[i]["most"] - (len(ds) - len(free)))
        if len(free) > room:
            kept = {free[p]["id"] for p in _spread_cap(free, g.emb_n, room, ties=True)} if room else set()
            out.update({d["id"]: ("part_full", parts[i]["most"]) for d in free if d["id"] not in kept})


def _moving_first(g, sounds, safe, out) -> None:
    left = [d for d in g.rec if d["id"] not in out]
    go = motion.moving([d["path"] for d in left], g.category)
    still = [d for d in left if d["path"] not in go and d["id"] not in safe and not _held(d)]
    room = max(0, int(STILL_POOL * _budget(g)) - (len(left) - len(still)))
    for d in sorted(still, key=lambda d: (not d.get("incumbent"), _tie(d), draw(sounds[d["id"]].rel)))[room:]:
        out[d["id"]] = ("static", None)


def settle_bands(rec, whole) -> None:
    """A band too small for a folder of its own joins the category's main one (whole): a library
    with three rim shots keeps them with its snares."""
    by = defaultdict(list)
    for d in rec:
        by[d.get("band")].append(d)
    for band, ds in by.items():
        if band not in whole and len(ds) < FOLDER_MIN_FILES:
            for d in ds:
                d["band"] = d.get("band_else") or whole[0]

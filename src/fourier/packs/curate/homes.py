"""Routing: one home category for each sample.

compute_homes reads both classifiers (Sononym's class and category, Live's tags), takes the
candidates either places a sample in, and breaks ties by CLAP (agreement outranks a lone vote).
route_rows runs each row (a _Row) through its named steps in the order of packs/why.py's
ROUTE_STEPS.
The family veto, bands, phrase detection, misc FX and machine labels live here, with the
homes cache a session reuses (_get_homes).
"""
from __future__ import annotations

import os
import re
from collections import defaultdict
from dataclasses import dataclass, field
from collections.abc import Callable, Container
from typing import Any

import numpy as np

from ..curate_config import taxonomy_view as _tax   # config/taxonomy.yaml + an overlay's added categories
from ..curate_config import (
    LOOP_STYLES, PACK_HOME, FX_BAND_PHRASES, TOPS_PHRASES, GENERIC_ACOUSTIC_TAGS, ACOUSTIC_NAME_RE,
    ACOUSTIC_ABLETON_TAGS, WIND_NAME_RE, STRING_NAME_RE, WAVE_PATH_RE, BPM_NAME_RE,
    BPM_KEY_NAME_RE, PHRASES_CATEGORY, PHRASE_LOOP_DIR_RE, PHRASE_ONESHOT_DIR_RE,
    PHRASE_DIR_STRONG_RE, PHRASE_NOT_RE, PHRASE_GENRE_RE, PHRASE_DUR, PHRASE_ACID_RE,
    PHRASE_BASS_RE, PHRASE_BASS_TAGS, PHRASE_CHORDS_RE, PHRASE_CHORDS_TAGS, PHRASE_ROLES,
    PHRASE_ROLE_PHRASES, KEYBOARD_NAME_RE, KEYS_EXCLUDE, KEYS_CHORD_HOME, PIANO_ANCHOR, PIANO_ANTI,
    CATEGORIES, STAB_CHORD_FROM, SCRATCH_FROM, SCRATCH_HOME, FX_SCRATCH_PHRASES, DRUM_NAME_FROM,
    FX_TRANSITION_FROM, DRUM_MACHINES, SYNTH_MACHINES, DRUM_NAME_RULES, DEMO_PATH, RIM_NAME_RE,
    INST_ROUTED_PACKS, ORCH_PACK_EXCLUDE)
from ...places import library_rel
from ...metadata.rows import HOME_FIELDS, fetch, sample_select
from ..rules import (
    pack_of, as_list, canonical_of, classifier_votes, is_long_wavetable, is_fx_transition,
    wave_band, cymbal_band, keyboard_band, hat_band, fx_band, fx_drum_leak, mallet_label, acoustic_tagged,
    loop_band, acoustic_band, is_plucked, is_mallet_named, is_acoustic_named, is_organ_named,
    is_wind_named, perc_sourced, orch_path, plucked_label, is_keys, is_chord, is_stab,
    stab_named, is_named_stab, scratch_named, drum_named_in, drum_name_wins,
    drum_folder_wins, fx_folder_veto, fx_transition_shaped, keys_candidates, is_ir,
    is_preview, name_reserved, is_loop_row, claimed_by, barred_from)

from .. import why_log
from ..why import READ_ROW, READ_VOTES, ROUTE_STEPS
from . import prompts
from .prompts import prepare_prompts
from ..tempo import _resolve_tempo
from .folders import STAB_MAX_S, folder_kind, named_home
from .fetch import _mirror_dups, _with_name_tags
from .reach import _MisfiledIndex, _misfiled_index


# A DRUMLOOPS member must show Ableton evidence of being a DRUM loop. Sononym's
# generic "Loop" class also covers bassline/lead/vocal/FX loops, and har_max + the
# CLAP gate miss the low-harmonicity ones (a sweep or a repeating synth riff), so a
# loop that carries no drum tag is dropped when cfg sets drum_tag_required.
DRUM_LOOP_TAGS = ("Drum Loop", "Kick", "Snare Hit", "Closed Hihat", "Open Hihat", "Clap",
                  "Rim", "Ride", "Crash", "Low Tom", "Mid Tom", "High Tom", "Conga",
                  "Cowbell", "Shaker", "Tambourine", "Bongo", "Timbale", "Pedal Hihat",
                  "Splash", "Snare Articulation", "Misc Percussion")


def _has_drum_tag(ableton_tags):
    return any(t in DRUM_LOOP_TAGS for t in ableton_tags)


# ---------------------------------------------------------------------------
# Cross-family home veto: trust Ableton's front-end classification. A file whose
# Ableton tags point only to one sonic family should not be homed into a category
# of a different family just because CLAP finds it acoustically close (e.g. a
# "Synth Bass" landing in KICKS because a bass reads as kick-ish). The veto only
# runs for categories where Ableton's tag vocabulary is reliable; the coarse ones
# (gated categories, SCRATCHES, MALLETS, BLIPS -- which Ableton lumps under Solo Voice / Field &
# Foley / Sound FX) are exempt so their finer Fourier home is never overridden.
_AB_FAMILY = {}
for _t in ("Kick", "Snare Hit", "Closed Hihat", "Open Hihat", "Pedal Hihat", "Clap", "Rim",
           "Ride", "Crash", "Splash", "Low Tom", "Mid Tom", "High Tom", "Conga", "Bongo",
           "Cowbell", "Shaker", "Tambourine", "Timbale", "Wood", "Woodblock", "Cabasa",
           "Guiro", "Djembe", "Tabla", "Gong", "Misc Percussion", "Snare Articulation",
           "Misc Cymbal", "Drum Loop"):
    _AB_FAMILY[_t] = "drum"
for _t in ("Synth Bass", "808 Bass", "Electric Bass", "Upright Bass", "Acoustic Bass",
           "Double Bass", "Lead", "Synth Keys", "Synth Plucked", "Misc Plucked", "Pad",
           "Atmosphere", "Bell", "Bell Chromatic", "Chime", "Piano", "Electric Piano",
           "Organ", "Clav", "Synth Strings", "Synth Brass", "Synth Mallets", "Synth Woodwind",
           "Cello", "Violin", "Viola", "Flute", "Sax", "Trumpet", "Trombone", "Tuba",
           "French Horn", "Clarinet", "Oboe", "Bassoon", "Xylophone", "Vibraphone", "Marimba",
           "Glockenspiel", "Harp", "Sitar", "Electric Guitar", "Acoustic Guitar",
           "Classical Guitar", "Misc Keys", "Misc Mallets", "Misc Strings", "Misc Woodwind",
           "String Ensemble", "Brass Ensemble"):
    _AB_FAMILY[_t] = "tonal"
for _t in ("Solo Voice", "Synth Voice", "Choir", "Speech"):
    _AB_FAMILY[_t] = "vocal"
for _t in ("Sound FX", "Sweep", "Impact", "Noise", "Field & Foley"):
    _AB_FAMILY[_t] = "fx"

# Fourier categories whose Ableton family is trustworthy enough to veto a
# conflicting home. Where the two disagree on the family, Ableton is usually the one
# that's right (Sononym can file water-slaps/hammers/synth-FX as snares/subs, 808
# bass hits as kicks, and cymbal crashes under "Tone Stabs & Orch. Hits" ->
# STABS), so a clear foreign Ableton family overrides the CLAP tiebreak. STABS and
# BLIPS are guarded as tonal (keeping drum and vocal hits out).
# Exempt (never vetoed): the categories Ableton's vocabulary handles coarsely --
# gated categories, SCRATCHES, MALLETS (lumped as Solo Voice / Field & Foley / Sound FX) -- plus FX
# itself, the intended catch-all sink.
CATEGORY_AB_FAMILY = {
    "KICKS": "drum", "SNARES": "drum", "HATS": "drum", "CLAPS": "drum",
    "TOMS": "drum", "PERC": "drum", "CYMBALS": "drum",
    "SUB": "tonal", "SYNTH": "tonal", "PADS": "tonal", "STABS": "tonal", "BLIPS": "tonal",
    "VOX": "vocal",
}


def _family_veto(cand, ableton_tags):
    """Drop candidate categories whose (trusted) family conflicts with what Ableton
    says the file is. Never returns empty -- if the veto would remove every
    candidate, the original set is kept (Ableton is a tiebreaker, not a nuke)."""
    fams = {_AB_FAMILY[t] for t in ableton_tags if t in _AB_FAMILY}
    if not fams:
        return cand
    kept = {c for c in cand if CATEGORY_AB_FAMILY.get(c) is None or CATEGORY_AB_FAMILY[c] in fams}
    return kept or cand


KIT_CATS = _tax.with_role("kit")


# ---------------------------------------------------------------------------
# Bands (curate_config: HAT_*, FX_*, LOOP_*): sub-groups clustered on their own
# ---------------------------------------------------------------------------
BAND_ORDER = {**_tax.bands(), "phrase": PHRASE_ROLES}
BAND_ORDER["loop"] = (*BAND_ORDER["loop"], *LOOP_STYLES)


def _band_of(btype, filename, duration=None, sample_rate=None, son_labels=(), ab_tags=(),
             chroma=None, harmonicity=None, min_chroma=1.6, pack=None, rel=None):
    """Band label for a sample under a category's band rule (None if it has none)."""
    if btype == "wave":
        return wave_band(duration, sample_rate, filename)
    if btype == "chord":
        return "chord" if is_chord(filename, chroma, min_chroma, harmonicity) else "note"
    if btype == "keys":
        return keyboard_band(filename, ab_tags) or _band_of("chord", filename, chroma=chroma, harmonicity=harmonicity,
                                                            min_chroma=min_chroma)
    if btype == "snare":
        return "rim" if RIM_NAME_RE.search(filename or "") else "snare"
    if btype == "hat":
        return hat_band(filename, duration, rel)
    if btype == "cymbal":
        return cymbal_band(filename, son_labels, ab_tags)
    if btype == "fx":
        return fx_band(son_labels, ab_tags, filename, rel)
    if btype == "loop":
        return loop_band(filename, ab_tags, rel)
    if btype == "acoustic":
        return acoustic_band(filename, ab_tags, pack, rel)
    if btype == "phrase":
        return _phrase_role(filename, rel, ab_tags, son_labels)
    return None


_KEYBOARD_WORDS = {"electric": {"electric", "rhodes", "wurlitzer", "tine"}, "organ": {"organ"},
                   "clav": {"clav", "clavinet"}}
_HAT_OPEN_WORDS = {"open", "sizzly", "washy", "half", "long"}
_HAT_CLOSED_WORDS = {"closed", "pedal", "tight", "short", "ticky"}


def _band_phrase_ok(btype, band, phrase):
    """May a family in this band be named by this phrase? (a closed-hat folder isn't
    "open hi-hat", a chord folder isn't a "note", an impact isn't "ocean waves")"""
    w = set(re.split(r"[^a-z0-9]+", phrase.lower()))
    if btype == "chord":
        return not (w & ({"note"} if band == "chord" else {"chord", "chords"}))
    if btype == "keys":                     # an organ folder isn't "grand piano", nor a piano's "clavinet"
        said = {b for b, ws in _KEYBOARD_WORDS.items() if w & ws}
        return said == {band} if band in _KEYBOARD_WORDS else not said and _band_phrase_ok("chord", band, phrase)
    if btype == "snare":
        return band != "rim" and not w & {"rim", "rimshot"}     # (a rim folder's lead says it: "rim-dark")
    if btype == "hat":
        return not (w & (_HAT_CLOSED_WORDS if band == "open" else _HAT_OPEN_WORDS))
    if btype == "cymbal":                   # a ride folder isn't "crash cymbal", and back
        other = {"ride": {"crash", "splash", "china", "wash"}, "crash": {"ride", "bell"},
                 "cymbal": {"ride", "crash", "splash", "china"}}[band] if band in ("ride", "crash", "cymbal") else set()
        return not (w & other)
    if btype == "fx" and band == "scratch":
        return phrase in FX_SCRATCH_PHRASES
    if btype == "fx" and band in FX_BAND_PHRASES:
        return phrase in FX_BAND_PHRASES[band]
    if btype == "loop":                     # tops named only by tops phrases, breaks never
        return band in ("full", "tops") and (phrase in TOPS_PHRASES) == (band == "tops")
    if btype == "phrase" and band in PHRASE_ROLE_PHRASES:   # a bassline folder isn't "string swell"
        return phrase in PHRASE_ROLE_PHRASES[band]
    return True


_NAME_WORD = {"pizz": "pizzicato", "sax": "sax", "horns": "horn", "vibes": "vibraphone"}


def _acoustic_name_label(name):
    """Instrument word from an ACOUSTIC file's name: plucked string, tuned percussion,
    then a wind or string word ("Bowed Glass" -> "bowed")."""
    if is_plucked(name):
        return plucked_label(name)
    if is_mallet_named(name):
        return mallet_label(name)
    for rx in (WIND_NAME_RE, STRING_NAME_RE):
        m = rx.search(name or "")
        if m:
            w = re.sub(r"[^a-z0-9]+", "-", m.group(0).lower()).strip("-")
            return _NAME_WORD.get(w, w)
    return None


def _keys_anchors():
    """(piano anchor, anti anchor): the same CLAP test PIANO gates with."""
    out = []
    for ph in (PIANO_ANCHOR, PIANO_ANTI):
        T = np.stack([prompts.embed_text(p) for p in ph])
        a = T.mean(0)
        out.append(a / (np.linalg.norm(a) + 1e-9))
    return tuple(out)


KEYS_PHRASE_WORDS = {"piano", "rhodes", "keys", "key", "wurlitzer", "clavinet", "clav"}
KEYS_FAMILY_SHARE = 0.5


def _keys_phrase_cols(phrases):
    """Boolean per phrase: does it name a keyboard instrument?"""
    return np.array([bool(set(re.split(r"[^a-z0-9]+", p.lower())) & KEYS_PHRASE_WORDS)
                     for p in phrases], dtype=bool)


def _keys_phrase_mask(keys_shares, phrases):
    """Boolean clusters x phrases mask of phrases a family may NOT take: a family whose
    files are mostly keys (by name) is named by a keys phrase when the vocabulary has
    one ("pizzicato stab" on a folder of piano chords is the failure this prevents)."""
    kp = _keys_phrase_cols(phrases)
    mask = np.zeros((len(keys_shares), len(phrases)), bool)
    if kp.any():
        for j, sh in enumerate(keys_shares):
            if sh >= KEYS_FAMILY_SHARE:
                mask[j] = ~kp
    return mask


_MACHINE_RX = [(lab, re.compile(p, re.I)) for lab, p in DRUM_MACHINES]
_SYNTH_MACHINE_RX = [(lab, re.compile(p, re.I)) for lab, p in SYNTH_MACHINES]


def _machine_label(path):
    """The drum machine a sample's path names (DRUM_MACHINES), else None."""
    rel = library_rel(path or "")
    for text_ in (os.path.basename(rel), rel):      # the filename names the machine first
        for lab, rx in _MACHINE_RX:
            if rx.search(text_):
                return lab
    return None


def _unify_twin_homes(homes, hash_of, routes=None, second_best=frozenset()):
    """Give byte-identical samples (same file_hash) the home of the lowest id among
    them -- PHRASES if any copy is a phrase, so a phrase's twin can't sit in a one-shot
    folder, else the category that claims one of them, for a copy without a home too. Mutates homes (and the routes of the ones it moves, rule "twin"); returns how
    many homes moved."""
    by_hash = defaultdict(list)
    for sid in homes:
        h = hash_of.get(sid)
        if h:
            by_hash[h].append(sid)
    moved = 0
    claiming = {c for c, cfg in CATEGORIES.items() if cfg.get("claims")}
    claims = {h: min(i for i in ids if homes[i] in claiming) for h, ids in by_hash.items() if any(homes[i] in claiming for i in ids) and not any(homes[i] == PHRASES_CATEGORY for i in ids)}
    if claims:
        for sid, h in hash_of.items():
            if h in claims and sid not in homes:
                homes[sid] = homes[claims[h]]
                moved += 1
                if routes is not None and sid in routes:
                    routes[sid] = ["twin", homes[sid], claims[h]] + routes[sid][3:]
    for h, ids in by_hash.items():
        if len(ids) > 1:
            src = min((i for i in ids if i not in second_best), default=min(ids))    # (a copy no rule bars says it best)
            home = homes[src]
            if any(homes[i] == PHRASES_CATEGORY for i in ids):
                home = PHRASES_CATEGORY
                src = min(i for i in ids if homes[i] == PHRASES_CATEGORY)
            elif h in claims:
                src = claims[h]
                home = homes[src]
            for i in ids:
                if homes[i] != home:
                    homes[i] = home
                    moved += 1
                    if routes is not None and i in routes:
                        routes[i] = ["twin", home, src] + routes[i][3:]
    return moved


def _stay_filed(homes, rows, routes=None):
    """Home every sound you said is filed right in its category (ratings.filed), whatever the rules made of it. Where they
    disagree its route is rule "filed", with the rule that wanted another category and which: [rule, category]."""
    from ..ratings import filed
    from .gate import _row_override
    said = filed()
    mine = [r for r in rows if r.path in said]
    was = {r.id: why_log.route_of({str(r.id): (routes or {}).get(r.id)}, r.id) for r in mine}
    for r in mine:
        at = homes[r.id] = said[r.path]
        got = was[r.id]
        if got is None:
            continue
        rule, wants, src, *votes, steps = got
        if rule == "twin" and was.get(src):             # (the rule that homed the copy it follows)
            rule, _w, _d, *votes, steps = was[src]
        if rule == "votes":                             # (what took the category out of the vote, if a rule did)
            rule = next((s for s, d in reversed(steps) if isinstance(d, list) and at in d), rule)
        name = _row_override(r)[1]
        if name and got[0] != "claimed":                # (selection's: it beats routing)
            rule, wants = "override", name
        if routes is not None and wants != at:
            routes[r.id] = ["filed", at, [rule, wants] if wants else None, *votes, steps]


# ---------------------------------------------------------------------------
# Two-classifier home resolution: union candidacy, agreement-weighted, CLAP tie-break
# ---------------------------------------------------------------------------
_HOMES_CACHE = {}


def compute_homes(session, emb_n, id2row, log=print, routes=None):
    """Resolve each sample to a single home category from BOTH classifiers.

    A sample is a candidate wherever Sononym (class + category) OR Ableton's auto
    tags place it. Support = 2 when both sources agree on a category, 1 for a lone
    vote. The home is the highest-support candidate; ties are broken by which
    category's CLAP phrase-anchor the sample sits closest to. Instrument packs are
    routed separately and excluded here.

    Returns (homes, support, votes):
      homes[sid]           -> chosen category
      support[(sid, cat)]  -> 1 or 2
      votes[sid]           -> {son_labels, ab_tags, son_cats, ab_cats}
    `routes`, a dict, gets each sample's route (route_rows), which `fourier why` reads.
    """
    rows = _with_name_tags(session, fetch(session, sample_select(*HOME_FIELDS, session=session)))
    return route_rows(rows, emb_n, id2row, _mirror_dups(session), log, routes)


def route_rows(rows, emb_n, id2row, mirrors=frozenset(), log=print, routes=None):
    """compute_homes for these rows (the columns HOME_FIELDS names, with Live's tags or the
    names standing in). `routes`, a dict, gets for each row the rule that decided its home,
    or that left it without one (packs/why_log.py: route_of):
    sample id -> [rule, home, detail, Sononym's votes, the tags' votes, steps], with each
    rule id one of packs/why.py's PRECEDENCE and steps the earlier rules that changed its
    candidates ([rule, detail], in order).

    Each row gets a fresh _Row and passes the steps of packs/why.py's ROUTE_STEPS in order
    (_STEPS): two read the row and its votes, the rest are rules, and the first rule that
    decides its home, or leaves it without one, ends its route. Then byte-identical copies take
    one home (_unify_twin_homes), and a sound you said is filed right goes back where it is (_stay_filed)."""
    t = _route_setup(emb_n, id2row, mirrors, routes, {r.path: r.id for r in rows})
    for r in rows:
        t.say.row(r.id)
        row = _Row(r)
        for _step_id, step in _STEPS:
            if step(t, row):
                break
    # byte-identical copies (the same sample shipped in two packs) share one home, so the
    # same audio can't land in two categories (in-category hash dedup then keeps one)
    n_unified = _unify_twin_homes(t.homes, {r.id: r.file_hash for r in rows}, routes, t.second_best)
    log(f"Homes: {n_unified:,} duplicate copies moved to their twin's home")
    _stay_filed(t.homes, rows, routes)
    if t.phrases_on:
        log(f"Homes: {t.n_phrases:,} musical phrases routed to {PHRASES_CATEGORY}")
    log(f"Homes: {t.n_chord_stabs:,} chord- or stab-named one-shots routed to STABS")
    log(f"Homes: {t.n_named_drums:,} drum- or scratch-named one-shots routed by their name")
    log(f"Homes: {t.n_folder_named:,} one-shots routed to the category their folder names")
    log(f"Homes: {len(t.homes):,} samples routed; {t.n_multi:,} multi-candidate, "
        f"{t.n_conflict:,} source-conflicts resolved by support+CLAP; "
        f"{t.n_keys:,} keys kept out of {'/'.join(sorted(KEYS_EXCLUDE))} "
        + (f" ({t.n_keys_chords:,} chords offered to {KEYS_CHORD_HOME})" if KEYS_CHORD_HOME else ""))
    return t.homes, t.support, t.votes


@dataclass
class _Route:
    """What route_rows' steps share across rows: the categories' CLAP anchors, Live's tags by
    category and the Misfiled ratings (set once by _route_setup), and what routing returns
    and counts. A row's own state is its _Row."""
    emb_n: np.ndarray           # unit CLAP embeddings, one row per indexed sample
    id2row: dict[int, int]      # sample id -> its row in emb_n
    mirrors: Container[str]     # paths of copies in a mirror folder
    say: _Say                   # records each row's route
    part: dict[str, dict]       # the categories that take files by home
    anchors: dict[str, np.ndarray]      # ...and each one's CLAP anchor
    tag2cats: dict[str, set[str]]       # Live's tag -> the categories it votes for
    keys_anchors: tuple[np.ndarray, np.ndarray]     # (piano anchor, anti anchor)
    piano_min_chroma: float
    phrases_on: bool            # PHRASES is a category
    misfiled: _MisfiledIndex    # rated and detected Misfiled verdicts
    claims: bool = False        # an added category claims files (rules.claimed_by)
    # what routing returns (compute_homes) and counts for its log
    homes: dict[int, str] = field(default_factory=dict)
    support: dict[tuple[int, str], int] = field(default_factory=dict)
    votes: dict[int, dict] = field(default_factory=dict)
    n_keys: int = 0
    n_keys_chords: int = 0
    n_multi: int = 0
    n_conflict: int = 0
    n_phrases: int = 0
    n_chord_stabs: int = 0
    n_named_drums: int = 0
    n_folder_named: int = 0
    _barred: tuple[str | None, set] = field(default_factory=lambda: (None, set()))    # the row asked last, and what bars it
    second_best: set[int] = field(default_factory=set)      # the files a NEVER_IN rule sent on (never_in)

    def misfiled_in(self, r) -> set:
        """The categories r is rated (or detected) Misfiled in."""
        return self.misfiled.categories(r.path, file_hash=r.file_hash, dur=r.duration_s)

    def barred_from(self, r) -> set:
        """The categories the library's own rule keeps r out of (NEVER_IN)."""
        if self._barred[0] != r.path:                       # (asked several times of a row)
            self._barred = r.path, barred_from(r.rel_path or library_rel(r.path or ""), as_list(r.ableton_tags))
        return self._barred[1]

    def kept_out(self, r, category) -> bool:
        """Whether the category a rule would send r to can't have it: rated Misfiled there, or barred by the
        library's own rule, which makes the home it gets instead a second best (_unify_twin_homes)."""
        if category in self.barred_from(r):
            self.second_best.add(r.id)
            return True
        return category in self.misfiled_in(r)


@dataclass
class _Row:
    """One row's route so far: what the read_row and read_votes steps read of it, and what the
    rules before leave for the ones after. route_rows makes a new one for each row."""
    r: Any                      # the sample row (metadata/rows.py; SampleRow doesn't declare
                                # every field routing reads)
    pack: str = ""              # its pack (read by the inst_pack step)
    # read_row
    fn: str = ""                # its file name
    son_labels: list = field(default_factory=list)    # Sononym's categories
    ab_tags: list = field(default_factory=list)       # Live's tags (or the names standing in)
    is_oneshot: bool = False    # by its classes
    is_loop: bool = False
    oneshot: bool = False       # a one-shot and no loop
    drum: str | None = None     # the drum a classifier agrees its name or drum-hit folder names
    dfold: str | None = None    # ...when only the folder names it
    trn_named: bool = False     # named as a riser / downlifter / sweep, in a shape FX takes
    trn: bool = False           # ...and not rated Misfiled in FX
    acu_by: str | None = None   # what reserves it for ACOUSTIC: tags, name, wind or folder
    reserved: bool = False      # reserved for ACOUSTIC, its pack not excluded
    trn_acoustic: bool = False  # an acoustic-reserved transition the drum rule doesn't take
    # read_votes
    son_cats: set[str] = field(default_factory=set)   # the categories Sononym votes for
    ab_cats: set[str] = field(default_factory=set)    # ...and Live's tags, plus the naming rules'
    cand: set[str] = field(default_factory=set)       # the candidate homes left
    # left by the rules
    organ: bool = False         # a named organ one-shot (organ)
    keyz: bool = False          # heard as keys (keys)
    scr: bool = False           # a named scratch one-shot (scratch)
    dn: str | None = None       # the one drum its name names (drum_name, second act)
    dn_took: bool = False       # ...and drum_name took it


def _route_setup(emb_n, id2row, mirrors, routes, pid) -> _Route:
    """The categories that take files by home and their CLAP anchors, Live's tags by category,
    the keys anchors and the Misfiled ratings (pid: path -> sample id)."""
    from ..curate_config import ABLETON_TAGS_BY_CATEGORY
    from ..ratings import misfiled_map

    part = {cat: cfg for cat, cfg in CATEGORIES.items()
            if cfg["kind"] in ("oneshot", "loop", "gated")}
    anchors = {}
    for cat, cfg in part.items():
        T = np.stack([prompts.embed_text(p) for p in cfg["phrases"]])
        a = T.mean(0)
        anchors[cat] = a / (np.linalg.norm(a) + 1e-9)
    tag2cats: dict[str, set[str]] = defaultdict(set)
    for cat in part:
        for tag in ABLETON_TAGS_BY_CATEGORY.get(cat, []):
            tag2cats[tag].add(cat)
    keys_anchors = _keys_anchors()
    piano_min_chroma = CATEGORIES.get("PIANO", {}).get("min_chroma", 1.6)
    phrases_on = PHRASES_CATEGORY in CATEGORIES
    misfiled = _misfiled_index(misfiled_map(), emb_n, id2row, pid=pid)
    return _Route(emb_n, id2row, mirrors, _Say(routes), part, anchors, tag2cats, keys_anchors,
                  piano_min_chroma, phrases_on, misfiled, any(cfg.get("claims") for cfg in part.values()))


# The steps, in ROUTE_STEPS' order: each takes the row in hand and returns True when a rule
# decided its route.

def _not_analyzed(t: _Route, row: _Row) -> bool:
    """No CLAP embedding yet: no home until it's analyzed."""
    if row.r.id not in t.id2row:
        t.say("not_analyzed")
        return True
    return False


def _mirror(t: _Route, row: _Row) -> bool:
    """A copy in a mirror folder: left out, the original counts."""
    if row.r.path in t.mirrors:
        t.say("mirror")
        return True
    return False


def _claimed(t: _Route, row: _Row) -> bool:
    """A file a library's added category claims by its path, Live's tags and its length homes there,
    ahead of every vote and of the instrument packs; never an impulse response, a preview or a phrase."""
    r = row.r
    c = claimed_by(r.rel_path or library_rel(r.path or ""), as_list(r.ableton_tags), r.duration_s) if t.claims else None
    if not c or t.kept_out(r, c) or name_reserved(r.filename) not in (None, c) \
            or PACK_HOME.get(pack_of(r.rel_path, r.path), c) != c or is_ir(r.rel_path, r.path) or is_preview(r.rel_path, r.path) \
            or (t.phrases_on and _is_phrase(r)):
        return False
    t.homes[r.id] = c
    t.support[(r.id, c)] = 1
    t.votes[r.id] = dict(son_labels=as_list(r.categories), ab_tags=as_list(r.ableton_tags), son_cats=[], ab_cats=[c])
    t.say("claimed", c)
    return True


def _inst_pack(t: _Route, row: _Row) -> bool:
    """Reads the row's pack. An instrument-routed pack: no home (its instrument category
    takes it)."""
    r = row.r
    row.pack = pack_of(r.rel_path, r.path)
    if INST_ROUTED_PACKS.search(row.pack):
        t.say("inst_pack", None, row.pack)
        return True
    return False


def _ir_preview(t: _Route, row: _Row) -> bool:
    """An impulse response, a preview or a long wavetable: left out."""
    r = row.r
    if is_ir(r.rel_path, r.path):
        t.say("ir_preview", None, "impulse response")
        return True
    if is_preview(r.rel_path, r.path):
        t.say("ir_preview", None, "preview")
        return True
    if is_long_wavetable(r.rel_path or library_rel(r.path or ""), r.duration_s):
        t.say("ir_preview", None, "long wavetable")
        return True
    return False


def _phrase(t: _Route, row: _Row) -> bool:
    """A musical phrase homes in PHRASES ahead of every one-shot vote (and of the acoustic
    reservation: a guitar riff is a phrase), unless it was rated Misfiled there."""
    r = row.r
    if t.phrases_on and _is_phrase(r) and not t.kept_out(r, PHRASES_CATEGORY) \
            and name_reserved(r.filename) in (None, PHRASES_CATEGORY):
        t.homes[r.id] = PHRASES_CATEGORY
        t.support[(r.id, PHRASES_CATEGORY)] = 2
        t.votes[r.id] = dict(son_labels=as_list(r.categories), ab_tags=as_list(r.ableton_tags),
                             son_cats=[PHRASES_CATEGORY], ab_cats=[PHRASES_CATEGORY])
        t.n_phrases += 1
        t.say("phrase", PHRASES_CATEGORY)
        return True
    return False


def _reserved(t: _Route, row: _Row) -> bool:
    """A NAME_RESERVED word: that category's, whatever the votes say (selection keeps it out of every
    other); no home when it was rated Misfiled there or a rule bars it."""
    rv = name_reserved(os.path.basename(row.r.path or ""))
    if not rv:
        return False
    if t.kept_out(row.r, rv):
        t.say("reserved", None, rv)
        return True
    t.homes[row.r.id] = rv
    t.support[(row.r.id, rv)] = 1
    t.votes[row.r.id] = dict(son_labels=as_list(row.r.categories), ab_tags=as_list(row.r.ableton_tags), son_cats=[], ab_cats=[rv])
    t.say("reserved", rv, rv)
    return True


def _read_row(t: _Route, row: _Row) -> bool:
    """Reads what the rules from here need of the row: its shape, the drum a classifier agrees
    its name or drum-hit folder names, a named transition, and what reserves it for ACOUSTIC.
    Decides nothing."""
    r = row.r
    row.son_labels = as_list(r.categories)
    classes = as_list(r.classes)
    row.ab_tags = as_list(r.ableton_tags)
    row.fn = os.path.basename(r.path or "")
    row.is_oneshot = any("OneShot" in c for c in classes)
    row.is_loop = any("Loop" in c for c in classes)
    row.oneshot = row.is_oneshot and not row.is_loop
    _read_drum(t, row)
    # a named riser / downlifter / sweep (a one-shot by its class, or no shape) is FX's,
    # ahead of the acoustic reservations too when ACOUSTIC is in FX_TRANSITION_FROM
    row.trn_named = bool(fx_transition_shaped(row.is_oneshot, row.is_loop) and is_fx_transition(
        row.fn, r.rel_path or library_rel(r.path or "")))
    row.trn = row.trn_named and not t.kept_out(r, "FX")
    _read_reservation(row)
    row.trn_acoustic = row.reserved and not row.drum and row.trn and "ACOUSTIC" in FX_TRANSITION_FROM
    return False


def _read_drum(t: _Route, row: _Row) -> None:
    """A one-shot named as one kind of drum that a classifier also files with the drums is the
    drum rule's, not the acoustic or organ reservation's; and so is one only its drum-hit
    folder names, a drum by a classifier's vote (a numbered hit Live tags "Timpani")."""
    r, fn, ab_tags = row.r, row.fn, row.ab_tags
    drum = drum_name_wins(fn, canonical_of(r), ab_tags, r.rel_path or r.path) \
        if row.oneshot else None
    dfold = drum_folder_wins(fn, canonical_of(r), ab_tags, r.rel_path or r.path) \
        if row.oneshot and not drum else None
    drum = drum or dfold
    if drum and t.kept_out(r, drum):
        drum = dfold = None
    row.drum, row.dfold = drum, dfold


def _read_reservation(row: _Row) -> None:
    """What reserves a row for ACOUSTIC: plucked strings named as such, like the tagged ones;
    tuned percussion (xylophone, kalimba, church bell, ...); a named wind; or anything in an
    orchestra folder (ORCH_PATH_RE), loop class or not (a sustained tremolo reads as a loop to
    Sononym). Not in a pack ORCH_PACK_EXCLUDE names."""
    fn, ab_tags = row.fn, row.ab_tags
    row.acu_by = ("tags" if acoustic_tagged(ab_tags, fn, row.pack)
                  else "name" if row.oneshot and is_acoustic_named(fn, ab_tags)
                  else "wind" if not row.is_loop and is_wind_named(fn, ab_tags)
                  else "folder" if orch_path(row.r.rel_path) is not None else None)
    row.reserved = row.acu_by is not None and not ORCH_PACK_EXCLUDE.search(row.pack)


def _acoustic(t: _Route, row: _Row) -> bool:
    """An acoustic orchestral instrument (strings, winds, brass, classical guitar) is reserved
    for ACOUSTIC, out of the drum, synth and pad homes, unless the drum rule takes it; a
    reserved transition is left to the FX vote."""
    if row.reserved and not row.drum and not row.trn_acoustic and not t.kept_out(row.r, "ACOUSTIC"):
        t.say("acoustic", "ACOUSTIC", row.acu_by)
        return True
    return False


def _organ(t: _Route, row: _Row) -> bool:
    """A named organ one-shot (not a stab) is PIANO's, unless the drum rule takes it."""
    row.organ = not row.is_loop and is_organ_named(row.fn)
    if row.organ and not row.drum and not t.kept_out(row.r, "PIANO"):
        t.say("organ", "PIANO")
        return True
    return False


def _drum_name_claim(t: _Route, row: _Row) -> bool:
    """The drum rule's first act: a drum-named file the acoustic or organ rule would take."""
    if row.drum and row.drum != row.dfold and (row.reserved or row.organ):
        t.say.force("drum_name", {row.drum})
    return False


def _drum_folder_claim(t: _Route, row: _Row) -> bool:
    """...and one only its drum-hit folder names."""
    if row.drum and row.drum == row.dfold and (row.reserved or row.organ):
        t.say.force("drum_folder", {row.drum})
    return False


def _read_votes(t: _Route, row: _Row) -> bool:
    """Reads the votes: the categories Sononym and Live's tags place the row in are its
    candidates. Decides nothing."""
    son_cats, ab_cats = classifier_votes(t.part, canonical_of(row.r)), set()
    for tag in row.ab_tags:
        ab_cats |= t.tag2cats.get(tag, set())
    t.say.votes(son_cats, ab_cats)
    row.son_cats, row.ab_cats = son_cats, ab_cats
    row.cand = son_cats | ab_cats
    return False


def _unvoted(t: _Route, row: _Row) -> bool:
    """No candidate: no home (an acoustic-reserved transition no classifier placed is FX's)."""
    if not row.cand and row.trn_acoustic:
        row.cand = {"FX"}
    if not row.cand:
        t.say("unvoted")
        return True
    return False


def _family(t: _Route, row: _Row) -> bool:
    """Trust Ableton's front-end classification: drop cross-family homes."""
    row.cand = t.say.veto("family", row.cand, _family_veto(row.cand, row.ab_tags))
    return False


def _noise(t: _Route, row: _Row) -> bool:
    """A category's noise words in the name: never that category."""
    row.cand = t.say.veto("noise", row.cand, _name_filter_veto(row.cand, row.fn))
    return False


def _fx_drum_leak(t: _Route, row: _Row) -> bool:
    """A drum by Sononym whose only FX evidence is Live's "Sound FX": never FX."""
    if "FX" in row.cand and fx_drum_leak(row.son_labels, row.ab_tags):
        row.cand = t.say.veto("fx_drum_leak", row.cand, row.cand - {"FX"})
        if not row.cand:
            t.say("fx_drum_leak", None, ["FX"])
            return True
    return False


def _fx_folder(t: _Route, row: _Row) -> bool:
    """A laser, an uplifter or tape noise from an FX folder that the classifier hears as FX
    only (or not at all) isn't a pad, whatever Live's "Atmosphere" tag says."""
    r, before = row.r, row.cand
    row.cand = t.say.veto("fx_folder", row.cand, fx_folder_veto(
        row.cand, canonical_of(r), r.rel_path or library_rel(r.path or "")))
    if not row.cand:
        t.say("fx_folder", None, sorted(before))
        return True
    return False


def _keys(t: _Route, row: _Row) -> bool:
    """Keys never home in SYNTH/SUB/FX; a keys chord one-shot may home in STABS."""
    r = row.r
    if row.cand & KEYS_EXCLUDE and is_keys(row.fn, t.emb_n[t.id2row[r.id]], r.harmonicity,
                                             t.keys_anchors):
        row.keyz = True
        t.n_keys += 1
        chord = row.is_oneshot and not row.is_loop and is_chord(
            row.fn, r.chroma_concentration, t.piano_min_chroma, r.harmonicity)
        before = row.cand
        row.cand = t.say.veto("keys", row.cand, keys_candidates(row.cand, True, chord, is_stab(
            row.fn, r.duration_s, (r.n_events or 1) <= 1)))
        if KEYS_CHORD_HOME and KEYS_CHORD_HOME in row.cand \
                and KEYS_CHORD_HOME not in row.son_cats | row.ab_cats:
            row.ab_cats = row.ab_cats | {KEYS_CHORD_HOME}      # counts as one vote
            t.n_keys_chords += 1
        if not row.cand:
            t.say("keys", None, sorted(before))
            return True
    return False


def _scratch(t: _Route, row: _Row) -> bool:
    """A named scratch homes in FX (its scratch band) from any one-shot category
    (curate_config SCRATCH_NAME_RE; SCRATCHES was folded into FX)."""
    row.scr = bool(row.oneshot and scratch_named(row.fn, row.r.rel_path))
    if row.scr and row.cand & SCRATCH_FROM and not t.kept_out(row.r, SCRATCH_HOME):
        row.cand = t.say.force("scratch", {SCRATCH_HOME})
        row.ab_cats = row.ab_cats | {SCRATCH_HOME}
        t.n_named_drums += 1
    return False


def _fx_transition(t: _Route, row: _Row) -> bool:
    """A named riser / downlifter / sweep homes in FX (not PADS, SYNTH or ACOUSTIC); a file no
    classifier gave a shape counts as a one-shot here, and so does one the classifier calls a
    one-shot as well as a loop, whatever Live's tag says."""
    if row.trn and not row.scr and (row.cand & FX_TRANSITION_FROM or row.trn_acoustic):
        row.cand = t.say.force("fx_transition", {"FX"})
        row.ab_cats = row.ab_cats | {"FX"}
    return False


def _drum_name(t: _Route, row: _Row) -> bool:
    """The drum rule's second act: a file named as exactly one kind of drum homes in that drum
    category."""
    r = row.r
    dn = row.dn = drum_named_in(row.fn, r.rel_path or r.path, canonical_of(r), row.ab_tags) \
        if (row.oneshot and not row.scr) else None
    row.dn_took = bool(dn and "VOX" not in row.cand and row.cand & DRUM_NAME_FROM
                       and not t.kept_out(r, dn))
    if dn and row.dn_took:
        if row.cand != {dn}:
            t.n_named_drums += 1
        row.cand = t.say.force("drum_name", {dn})
        row.ab_cats = row.ab_cats | {dn}
    return False


def _drum_folder(t: _Route, row: _Row) -> bool:
    """...and one only its drum-hit folder names keeps its drum votes (drum_folder_wins),
    when drum_name didn't take it."""
    drums = {c for _rx, c in DRUM_NAME_RULES}
    if not row.dn_took and row.dfold and not row.scr and set() < row.cand & drums < row.cand:
        row.cand = t.say.force("drum_folder", row.cand & drums)
        t.n_named_drums += 1
    return False


def _perc_source(t: _Route, row: _Row) -> bool:
    """Acoustic percussion isn't a synth: a SYNTH candidate from a drum / percussion folder or
    an acoustic-percussion pack homes in PERC; a file no classifier gave a shape counts as a
    one-shot here."""
    r = row.r
    if not row.is_loop and not row.scr and "SYNTH" in row.cand and perc_sourced(r.rel_path, row.fn) \
            and not t.kept_out(r, "PERC"):
        row.cand = t.say.force("perc_source", {"PERC"})
        row.ab_cats = row.ab_cats | {"PERC"}
    return False


def _keys_named(t: _Route, row: _Row) -> bool:
    """A file named as keys isn't a drum (a "Piano Thud" is no kick, a "Piano Low 02" no tom)."""
    if not row.dn and KEYBOARD_NAME_RE.search(row.fn) and row.cand & KIT_CATS:
        before = row.cand
        row.cand = t.say.veto("keys_named", row.cand, row.cand - KIT_CATS)
        if not row.cand:
            t.say("keys_named", None, sorted(before))
            return True
    return False


def _stabs_named(t: _Route, row: _Row) -> bool:
    """STABS holds named stabs only (by their name, or a folder that says chords or stabs): Sononym's
    stab label alone isn't enough."""
    if "STABS" in row.cand and not stab_named(row.fn):
        if folder_kind(row.r.rel_path or library_rel(row.r.path or "")) == "chord":
            if (row.r.duration_s or 0) > STAB_MAX_S and "PADS" in t.part:    # (a chord that long is a pad)
                left = row.cand - {"STABS"}
                row.cand = t.say.veto("stabs_named", row.cand, left or {"PADS"})
                row.ab_cats = row.ab_cats if left else row.ab_cats | {"PADS"}
            return False
        row.cand = t.say.veto("stabs_named", row.cand, row.cand - {"STABS"})
        if not row.cand:
            t.say("stabs_named", None, ["STABS"])
            return True
    return False


def _stab(t: _Route, row: _Row) -> bool:
    """A short one-shot named as a chord or a stab is a stab, not a synth / bass / FX / blip /
    pad (a named riser / downlifter / sweep stays FX's, "Riser Chord", in the shapes the
    transition rule takes)."""
    r = row.r
    if not row.keyz and not row.dn and is_named_stab(row.fn, r.duration_s, r.n_events, row.oneshot) \
            and row.cand & STAB_CHORD_FROM and not row.trn_named and not t.kept_out(r, "STABS"):
        row.cand = t.say.force("stab", (row.cand - STAB_CHORD_FROM) | {"STABS"}, {"STABS"})
        row.ab_cats = row.ab_cats | {"STABS"}                    # counts as one vote
        t.n_chord_stabs += 1
    return False


def _folder_named(t: _Route, row: _Row) -> bool:
    """A folder that names one kind of sound (Bass, Chords, Vocals) and rules out the category the
    votes give goes to the one it names: listening would refuse the file where the votes put it, and
    a bass never offered to SUB goes nowhere."""
    if not row.oneshot or row.dn_took or row.scr or row.trn_named or not row.cand:
        return False
    r = row.r
    rel = r.rel_path or library_rel(r.path or "")
    name = re.sub(r"([a-z])([A-Z])", r"\1 \2", os.path.splitext(row.fn)[0].replace("_", " "))
    got = named_home(_most_voted(t, row), rel, name, r.duration_s)
    if got in t.part and not t.kept_out(r, got):
        row.cand = t.say.force("folder_named", {got})
        row.ab_cats = row.ab_cats | {got}
        t.n_folder_named += 1
    return False


def _never_in(t: _Route, row: _Row) -> bool:
    """A category the library's own rule keeps it out of (NEVER_IN): offered to its next-best."""
    no = t.barred_from(row.r)
    if row.cand & no:
        before = row.cand
        t.second_best.add(row.r.id)
        row.cand = t.say.veto("never_in", row.cand, row.cand - no)
        if not row.cand:
            t.say("never_in", None, sorted(before))
            return True
    return False


def _misfiled(t: _Route, row: _Row) -> bool:
    """Rated Misfiled in a category: re-home to the next-best candidate."""
    mc = t.misfiled_in(row.r)
    if mc:
        before = row.cand
        row.cand = t.say.veto("misfiled", row.cand, row.cand - mc)
        if not row.cand:
            t.say("misfiled", None, sorted(before))
            return True
    return False


def _most_voted(t: _Route, row: _Row) -> str:
    """The candidate with the most votes, a tie broken by the closest CLAP anchor."""
    v = t.emb_n[t.id2row[row.r.id]]
    return max(row.cand, key=lambda c: ((c in row.son_cats) + (c in row.ab_cats), float(v @ t.anchors[c]), c))


def _votes(t: _Route, row: _Row) -> bool:
    """The home: the candidate with the most votes (Sononym's and the tags', one each), a tie
    broken by the closest CLAP anchor."""
    r, cand, son_cats, ab_cats = row.r, row.cand, row.son_cats, row.ab_cats
    sup = {c: (1 if c in son_cats else 0) + (1 if c in ab_cats else 0) for c in cand}
    t.votes[r.id] = dict(son_labels=row.son_labels, ab_tags=row.ab_tags,
                         son_cats=sorted(son_cats), ab_cats=sorted(ab_cats))
    for c in cand:
        t.support[(r.id, c)] = sup[c]
    if len(cand) > 1:
        t.n_multi += 1
        if son_cats and ab_cats and son_cats != ab_cats:
            t.n_conflict += 1
    t.homes[r.id] = _most_voted(t, row)
    t.say.home(t.homes[r.id], sup)
    return True


# Each step by its id: one per place packs/why.py's ROUTE_STEPS lists it (the drum rules act
# twice). _STEPS puts them in that order.
_STEP_OF: dict[str, tuple[Callable[[_Route, _Row], bool], ...]] = {
    "not_analyzed": (_not_analyzed,), "mirror": (_mirror,), "claimed": (_claimed,), "inst_pack": (_inst_pack,),
    "ir_preview": (_ir_preview,), "phrase": (_phrase,), "reserved": (_reserved,), READ_ROW: (_read_row,),
    "acoustic": (_acoustic,), "organ": (_organ,), "drum_name": (_drum_name_claim, _drum_name),
    "drum_folder": (_drum_folder_claim, _drum_folder), READ_VOTES: (_read_votes,),
    "unvoted": (_unvoted,), "family": (_family,), "noise": (_noise,),
    "fx_drum_leak": (_fx_drum_leak,), "fx_folder": (_fx_folder,), "keys": (_keys,),
    "scratch": (_scratch,), "fx_transition": (_fx_transition,), "perc_source": (_perc_source,),
    "keys_named": (_keys_named,), "stabs_named": (_stabs_named,), "stab": (_stab,),
    "folder_named": (_folder_named,),
    "never_in": (_never_in,), "misfiled": (_misfiled,), "votes": (_votes,),
}


def _route_steps() -> list[tuple[str, Callable[[_Route, _Row], bool]]]:
    """[(step id, step)] in ROUTE_STEPS' order, each rule's acts taken in turn."""
    seen: dict[str, int] = defaultdict(int)
    out = []
    for sid in ROUTE_STEPS:
        out.append((sid, _STEP_OF[sid][seen[sid]]))
        seen[sid] += 1
    return out


_STEPS = _route_steps()


class _Say:
    """Writes route_rows' record of one row at a time: the votes, each rule that changed the
    candidates (a veto, or a rule that forced them), and then the rule that decided the home
    or left the row without one. Without a routes dict it records nothing."""

    def __init__(self, routes):
        self.routes = routes

    def row(self, sid):
        self.sid, self.son, self.ab, self.steps, self.forced = sid, [], [], [], None

    def votes(self, son_cats, ab_cats):
        self.son, self.ab = sorted(son_cats), sorted(ab_cats)

    def __call__(self, rule, home=None, detail=None):
        """The rule that decided (its own steps, if it took any, are said once: here)."""
        if self.routes is None:
            return
        got = [rule, home, detail, self.son, self.ab, [st for st in self.steps if st[0] != rule]]
        while len(got) > 3 and not got[-1]:
            got.pop()
        self.routes[self.sid] = got

    def veto(self, rule, before, after, detail=None):
        """after, with a step for rule when it took candidates out (a name reservation that
        leaves its category decides, unless a later rule changes that)."""
        if self.routes is not None and after != before:
            self.steps.append([rule, detail if detail is not None else sorted(before - after)])
            if rule == "reserved":
                self.forced = (rule, after)
        return after

    def force(self, rule, cats, owns=None):
        """cats, the candidates a naming rule leaves; the home is the rule's when it is one of
        `owns` (default: cats)."""
        if self.routes is not None:
            self.steps.append([rule, sorted(owns or cats)])
            self.forced = (rule, owns or cats)
        return cats

    def home(self, home, sup):
        """The decided home: the last rule that forced the candidates, when the home is its
        own, else the votes ({category: support}), with a "clap" step when CLAP broke a tie."""
        if self.routes is None:
            return
        top = sorted(c for c, n in sup.items() if n == max(sup.values()))
        if len(top) > 1:
            self.steps.append(["clap", top])
        if self.forced and home in self.forced[1]:
            rule, owns = self.forced
            self(rule, home, sorted(owns) if len(owns) > 1 else None)
        else:
            self("votes", home, dict(sorted(sup.items())))


_NOISE_RE = {c: re.compile(cfg["noise"], re.I) for c, cfg in CATEGORIES.items()
             if cfg.get("noise") and cfg["noise"] != r"(?!x)x"}


def _name_filter_veto(cand, filename):
    """Drop candidate homes whose filename filter (a category's `noise`) rejects the file,
    so it homes in its next candidate instead of vanishing at selection (a cymbal
    that voted MALLETS and PERC goes to PERC). Never empties the set."""
    kept = {c for c in cand if not (c in _NOISE_RE and _NOISE_RE[c].search(filename or ""))}
    return kept or cand


_FX_BAND_ANCHORS = {}


def _resolve_misc_fx(rec, emb_n):
    """Place each 'misc' FX record (no FX type from either library, not pitched) in the
    FX type whose phrases CLAP puts it closest to."""
    miss = [d for d in rec if d.get("band") == "misc"]
    if not miss:
        return
    bands = [b for b in FX_BAND_PHRASES if b not in ("synth", "riser", "downlifter")]   # named only
    if not _FX_BAND_ANCHORS:
        for b in FX_BAND_PHRASES:
            T = np.stack([prompts.embed_text(p) for p in FX_BAND_PHRASES[b]])
            a = T.mean(0)
            _FX_BAND_ANCHORS[b] = a / (np.linalg.norm(a) + 1e-9)
    A = np.stack([_FX_BAND_ANCHORS[b] for b in bands])
    for d in miss:
        d["band"] = bands[int(np.argmax(A @ emb_n[d["row"]]))]


def _get_homes(session, emb_n, id2row, log, out_dir=None):
    """compute_homes once for a session; its routes are written beside out_dir's why log by
    the first call that names one, then dropped."""
    key = (id(session), len(id2row))
    if key not in _HOMES_CACHE:
        prepare_prompts(log)
        _HOMES_CACHE.clear()
        routes: dict = {}
        _HOMES_CACHE[key] = [compute_homes(session, emb_n, id2row, log, routes), routes]
    got = _HOMES_CACHE[key]
    if out_dir is not None and got[1] is not None:
        why_log.write_routes(out_dir, got[1])
        got[1] = None
    return got[0]


# ---------------------------------------------------------------------------
# PHRASES: musical loops (curate_config PHRASES)
# ---------------------------------------------------------------------------
def _phrase_marked(rel_path, filename, is_loop):
    """How its producer marks a file as a phrase: 'name' (a tempo in the filename), 'folder'
    (a loop classed as one, in a loop folder not narrowed below by a one-shot folder:
    "Loops/Chords/..." is not, "Loops/Music Loops/..." is), else None."""
    if BPM_NAME_RE.search(filename or "") or BPM_KEY_NAME_RE.search(filename or ""):
        return "name"   # (a tempo-then-key name is a phrase only at whole bars: _is_phrase checks)
    if not is_loop:
        return None
    ev = False
    for seg in os.path.dirname(rel_path or "").split("/"):
        if PHRASE_ONESHOT_DIR_RE.search(seg) and not PHRASE_DIR_STRONG_RE.search(seg):
            ev = False
        elif PHRASE_LOOP_DIR_RE.search(seg):
            ev = True
    return "folder" if ev else None


def _in_loop_folder(rel_path):
    """True if a file sits in a loop folder (the folder test of _phrase_marked)."""
    return _phrase_marked(rel_path, "", True) == "folder"


def _phrase_near_text(rel_path, filename):
    """What says what a loop holds: its filename stem, the folder it sits in and any loop
    folder above ("Drum Loops", "vox loops"), with genre names ("Drum & Bass") removed.
    Other folders are pack and genre names ("Pack A", "Funk")."""
    segs = [x for x in os.path.dirname(rel_path or "").split("/") if x]
    near = segs[-1:] + [x for x in segs[:-1] if PHRASE_LOOP_DIR_RE.search(x)]
    near.append(os.path.splitext(os.path.basename(filename or ""))[0])
    return PHRASE_GENRE_RE.sub(" ", "/".join(near))


def _is_phrase(r):
    """True if a row (rel_path, path, filename, duration_s, ableton_tags, classes, categories,
    bpm, tempo_bpm, rex_bpm) is a musical phrase: marked by its producer, a whole number of bars at its
    tempo, PHRASE_DUR long, and musical (not drums, FX, a voice or a sample chain)."""
    path = getattr(r, "path", None) or ""
    rel = getattr(r, "rel_path", None) or library_rel(path)
    fn = getattr(r, "filename", None) or os.path.basename(path)
    dur = getattr(r, "duration_s", None)
    if not dur or not (PHRASE_DUR[0] <= dur <= PHRASE_DUR[1]):
        return False
    if _phrase_marked(rel, fn, is_loop_row(r)) is None:
        return False
    if PHRASE_NOT_RE.search(_phrase_near_text(rel, fn)):
        return False
    if (is_ir(rel) or is_preview(rel) or DEMO_PATH.search(rel)
            or WAVE_PATH_RE.search(os.path.dirname(rel)) or pack_of(rel, path) in PACK_HOME):
        return False
    ab = as_list(getattr(r, "ableton_tags", None))
    fams = {_AB_FAMILY[t] for t in ab if t in _AB_FAMILY}
    if _has_drum_tag(ab) or fams & {"drum", "vocal"} or fams == {"fx"}:
        return False
    son = as_list(getattr(r, "categories", None))
    if "tonal" not in fams and son and (not any(s.startswith("Tone") for s in son)
                                        or "Tone Voice & Acapella" in son):
        return False            # Sononym hears drums, FX or a voice, and Ableton no instrument
    bpm, _src = _resolve_tempo(fn, dur, getattr(r, "bpm", None), getattr(r, "tempo_bpm", None),
                               path=path or None, rex_bpm=getattr(r, "rex_bpm", None))
    return bpm is not None


def _phrase_role(filename, rel_path=None, ab_tags=(), son_labels=()):
    """PHRASES band: 'acid' (303 lines), 'bass', 'live' (played instruments: guitar, strings, brass, winds),
    'chords' (keys, pads, chord progressions) or 'lead'. The filename decides first, then
    the folder it sits in, then Ableton's tag, then Sononym's label."""
    stem = os.path.splitext(os.path.basename(filename or ""))[0]
    folder = os.path.basename(os.path.dirname(rel_path or ""))
    for text_ in (stem, folder):
        if PHRASE_ACID_RE.search(text_):
            return "acid"
        if PHRASE_BASS_RE.search(text_) and not re.search(r"bassoon", text_, re.I):
            return "bass"
        if ACOUSTIC_NAME_RE.search(text_) and not re.search(r"synth", text_, re.I):
            return "live"
        if PHRASE_CHORDS_RE.search(text_):
            return "chords"
    tags = set(ab_tags or ())
    if tags & set(PHRASE_BASS_TAGS):
        return "bass"
    # (a "SynthRiff" Ableton hears as a guitar is still a synth)
    if any(t in ACOUSTIC_ABLETON_TAGS and t not in GENERIC_ACOUSTIC_TAGS for t in tags) \
            and not re.search(r"synth", stem + "/" + folder, re.I):
        return "live"
    if tags & set(PHRASE_CHORDS_TAGS):
        return "chords"
    son = list(son_labels or ())
    if any(s.startswith("Tone Bass") for s in son):
        return "bass"
    if any(s.startswith("Tone Pads") for s in son):
        return "chords"
    return "lead"

"""Routing: one home category for each sample.

compute_homes reads both classifiers (Sononym's class and category, Live's tags), takes the
candidates either places a sample in, and breaks ties by CLAP (agreement outranks a lone vote).
The family veto, bands, phrase detection, misc FX and machine labels live here, with the
homes cache a session reuses (_get_homes).
"""
from __future__ import annotations

import os
import re
from collections import defaultdict

import numpy as np

from ..curate_config import taxonomy_view as _tax   # config/taxonomy.yaml + an overlay's added categories
from ..curate_config import (
    PACK_HOME, FX_BAND_PHRASES, TOPS_PHRASES, GENERIC_ACOUSTIC_TAGS, ACOUSTIC_NAME_RE,
    ACOUSTIC_ABLETON_TAGS, WIND_NAME_RE, STRING_NAME_RE, WAVE_PATH_RE, BPM_NAME_RE,
    BPM_KEY_NAME_RE, PHRASES_CATEGORY, PHRASE_LOOP_DIR_RE, PHRASE_ONESHOT_DIR_RE,
    PHRASE_DIR_STRONG_RE, PHRASE_NOT_RE, PHRASE_GENRE_RE, PHRASE_DUR, PHRASE_ACID_RE,
    PHRASE_BASS_RE, PHRASE_BASS_TAGS, PHRASE_CHORDS_RE, PHRASE_CHORDS_TAGS, PHRASE_ROLES,
    PHRASE_ROLE_PHRASES, KEYBOARD_NAME_RE, KEYS_EXCLUDE, KEYS_CHORD_HOME, PIANO_ANCHOR, PIANO_ANTI,
    CATEGORIES, STAB_CHORD_FROM, SCRATCH_FROM, SCRATCH_HOME, FX_SCRATCH_PHRASES, DRUM_NAME_FROM,
    FX_TRANSITION_FROM, DRUM_MACHINES, SYNTH_MACHINES, DRUM_NAME_RULES, DEMO_PATH,
    INST_ROUTED_PACKS, ORCH_PACK_EXCLUDE)
from ...places import library_rel
from ...metadata.rows import HOME_FIELDS, fetch, sample_select
from ..rules import (
    _pack_of, _as_list, _canonical_of, _classifier_votes, _is_long_wavetable, _is_fx_transition,
    _wave_band, _cymbal_band, _hat_band, _fx_band, _fx_drum_leak, _mallet_label, _acoustic_tagged,
    _loop_band, _acoustic_band, _is_plucked, _is_mallet_named, _is_acoustic_named, _is_organ_named,
    _is_wind_named, _perc_sourced, _orch_path, _plucked_label, _is_keys, _is_chord, _is_stab,
    _stab_named, _is_named_stab, _scratch_named, _drum_named_in, _drum_name_wins,
    _drum_folder_wins, _fx_folder_veto, _fx_transition_shaped, _keys_candidates, _is_ir,
    _is_preview, _name_reserved, _is_loop_row)

from .. import why_log
from . import prompts
from .prompts import prepare_prompts
from ..tempo import _resolve_tempo
from .fetch import _mirror_dups, _with_name_tags
from .reach import _misfiled_index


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


def _band_of(btype, filename, duration=None, sample_rate=None, son_labels=(), ab_tags=(),
             chroma=None, harmonicity=None, min_chroma=1.6, pack=None, rel=None):
    """Band label for a sample under a category's band rule (None if it has none)."""
    if btype == "wave":
        return _wave_band(duration, sample_rate, filename)
    if btype == "chord":
        return "chord" if _is_chord(filename, chroma, min_chroma, harmonicity) else "note"
    if btype == "hat":
        return _hat_band(filename, duration, rel)
    if btype == "cymbal":
        return _cymbal_band(filename, son_labels, ab_tags)
    if btype == "fx":
        return _fx_band(son_labels, ab_tags, filename, rel)
    if btype == "loop":
        return _loop_band(filename, ab_tags, rel)
    if btype == "acoustic":
        return _acoustic_band(filename, ab_tags, pack, rel)
    if btype == "phrase":
        return _phrase_role(filename, rel, ab_tags, son_labels)
    return None


_HAT_OPEN_WORDS = {"open", "sizzly", "washy", "half", "long"}
_HAT_CLOSED_WORDS = {"closed", "pedal", "tight", "short", "ticky"}


def _band_phrase_ok(btype, band, phrase):
    """May a family in this band be named by this phrase? (a closed-hat folder isn't
    "open hi-hat", a chord folder isn't a "note", an impact isn't "ocean waves")"""
    w = set(re.split(r"[^a-z0-9]+", phrase.lower()))
    if btype == "chord":
        return not (w & ({"note"} if band == "chord" else {"chord", "chords"}))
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
        return band != "classic" and (phrase in TOPS_PHRASES) == (band == "tops")
    if btype == "phrase" and band in PHRASE_ROLE_PHRASES:   # a bassline folder isn't "string swell"
        return phrase in PHRASE_ROLE_PHRASES[band]
    return True


_NAME_WORD = {"pizz": "pizzicato", "sax": "sax", "horns": "horn", "vibes": "vibraphone"}


def _acoustic_name_label(name):
    """Instrument word from an ACOUSTIC file's name: plucked string, tuned percussion,
    then a wind or string word ("Bowed Glass" -> "bowed")."""
    if _is_plucked(name):
        return _plucked_label(name)
    if _is_mallet_named(name):
        return _mallet_label(name)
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


def _unify_twin_homes(homes, hash_of, routes=None):
    """Give byte-identical samples (same file_hash) the home of the lowest id among
    them -- PHRASES if any copy is a phrase, so a phrase's twin can't sit in a one-shot
    folder. Mutates homes (and the routes of the ones it moves, rule "twin"); returns how
    many homes moved."""
    by_hash = defaultdict(list)
    for sid in homes:
        h = hash_of.get(sid)
        if h:
            by_hash[h].append(sid)
    moved = 0
    for ids in by_hash.values():
        if len(ids) > 1:
            src = min(ids)
            home = homes[src]
            if any(homes[i] == PHRASES_CATEGORY for i in ids):
                home = PHRASES_CATEGORY
                src = min(i for i in ids if homes[i] == PHRASES_CATEGORY)
            for i in ids:
                if homes[i] != home:
                    homes[i] = home
                    moved += 1
                    if routes is not None and i in routes:
                        routes[i] = ["twin", home, src] + routes[i][3:]
    return moved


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
    candidates ([rule, detail], in order)."""
    from ..curate_config import ABLETON_TAGS_BY_CATEGORY

    part = {cat: cfg for cat, cfg in CATEGORIES.items()
            if cfg["kind"] in ("oneshot", "loop", "gated")}
    anchors = {}
    for cat, cfg in part.items():
        T = np.stack([prompts.embed_text(p) for p in cfg["phrases"]])
        a = T.mean(0)
        anchors[cat] = a / (np.linalg.norm(a) + 1e-9)

    tag2cats = defaultdict(set)
    for cat in part:
        for t in ABLETON_TAGS_BY_CATEGORY.get(cat, []):
            tag2cats[t].add(cat)

    keys_anchors = _keys_anchors()
    piano_min_chroma = CATEGORIES.get("PIANO", {}).get("min_chroma", 1.6)
    n_keys = n_keys_chords = 0

    homes, support, votes = {}, {}, {}
    n_multi = n_conflict = n_phrases = n_chord_stabs = n_named_drums = 0
    phrases_on = PHRASES_CATEGORY in CATEGORIES
    from ..ratings import misfiled_map
    misfiled = _misfiled_index(misfiled_map(), emb_n, id2row, pid={r.path: r.id for r in rows})
    say = _Say(routes)
    for r in rows:
        say.row(r.id)
        if r.id not in id2row:
            say("not_analyzed")
            continue
        if r.path in mirrors:
            say("mirror")
            continue
        pack = _pack_of(r.rel_path, r.path)
        if INST_ROUTED_PACKS.search(pack):
            say("inst_pack", None, pack)
            continue
        if _is_ir(r.rel_path, r.path):
            say("ir_preview", None, "impulse response")
            continue
        if _is_preview(r.rel_path, r.path):
            say("ir_preview", None, "preview")
            continue
        if _is_long_wavetable(r.rel_path or library_rel(r.path or ""), r.duration_s):
            say("ir_preview", None, "long wavetable")
            continue
        # a musical phrase homes in PHRASES ahead of every one-shot vote (and of the acoustic
        # reservation: a guitar riff is a phrase), unless it was rated Misfiled there
        if phrases_on and _is_phrase(r) and PHRASES_CATEGORY not in misfiled.categories(
                r.path, file_hash=r.file_hash, dur=r.duration_s) and _name_reserved(r.filename) in (None, PHRASES_CATEGORY):
            homes[r.id] = PHRASES_CATEGORY
            support[(r.id, PHRASES_CATEGORY)] = 2
            votes[r.id] = dict(son_labels=_as_list(r.categories), ab_tags=_as_list(r.ableton_tags),
                               son_cats=[PHRASES_CATEGORY], ab_cats=[PHRASES_CATEGORY])
            n_phrases += 1
            say("phrase", PHRASES_CATEGORY)
            continue
        son_labels = _as_list(r.categories)
        classes = _as_list(r.classes)
        ab_tags = _as_list(r.ableton_tags)
        # acoustic orchestral instruments (strings/winds/brass/classical guitar) are
        # reserved for ACOUSTIC; keep them out of the drum/synth/pad homing entirely
        _fn = os.path.basename(r.path or "")
        is_oneshot = any("OneShot" in c for c in classes)
        is_loop = any("Loop" in c for c in classes)
        # ...but a one-shot named as one kind of drum that a classifier also files with the
        # drums is the drum rule's (below), not the acoustic or organ reservation's
        _drum = _drum_name_wins(_fn, _canonical_of(r), ab_tags, r.rel_path or r.path) \
            if is_oneshot and not is_loop else None
        # ...and so is one only its drum-hit folder names, a drum by a classifier's vote (a
        # numbered hit Live tags "Timpani")
        _dfold = _drum_folder_wins(_fn, _canonical_of(r), ab_tags, r.rel_path or r.path) \
            if is_oneshot and not is_loop and not _drum else None
        _drum = _drum or _dfold
        if _drum and _drum in misfiled.categories(r.path, file_hash=r.file_hash, dur=r.duration_s):
            _drum = _dfold = None
        # a named riser / downlifter / sweep (a one-shot by its class, or no shape) is FX's,
        # ahead of the acoustic reservations too when ACOUSTIC is in FX_TRANSITION_FROM
        _trn_named = _fx_transition_shaped(is_oneshot, is_loop) and _is_fx_transition(
            _fn, r.rel_path or library_rel(r.path or ""))
        _trn = _trn_named and "FX" not in misfiled.categories(r.path, file_hash=r.file_hash, dur=r.duration_s)
        # (plucked strings named as such are ACOUSTIC's, like the tagged ones; and tuned
        # percussion: xylophone, kalimba, church bell, ...; and a named wind, or anything in an
        # orchestra folder (ORCH_PATH_RE), loop class or not: a sustained tremolo reads as a
        # loop to Sononym)
        _acu_by = ("tags" if _acoustic_tagged(ab_tags, _fn, pack)
                   else "name" if is_oneshot and not is_loop and _is_acoustic_named(_fn, ab_tags)
                   else "wind" if not is_loop and _is_wind_named(_fn, ab_tags)
                   else "folder" if _orch_path(r.rel_path) is not None else None)
        _reserved = _acu_by is not None and not ORCH_PACK_EXCLUDE.search(pack)
        _acu = _reserved and not _drum
        _trn_acoustic = _acu and _trn and "ACOUSTIC" in FX_TRANSITION_FROM
        if _acu and not _trn_acoustic:
            say("acoustic", "ACOUSTIC", _acu_by)
            continue
        # a named organ one-shot (not a stab) is PIANO's
        _organ = not is_loop and _is_organ_named(_fn)
        if _organ and not _drum:
            say("organ", "PIANO")
            continue
        if _drum and (_reserved or _organ):       # (the drum rule took it from the reservation)
            say.force("drum_folder" if _drum == _dfold else "drum_name", {_drum})

        son_cats, ab_cats = _classifier_votes(part, _canonical_of(r)), set()
        for t in ab_tags:
            ab_cats |= tag2cats.get(t, set())
        say.votes(son_cats, ab_cats)

        cand = son_cats | ab_cats
        if not cand and _trn_acoustic:
            cand = {"FX"}        # an acoustic-reserved transition no classifier placed
        if not cand:
            say("unvoted")
            continue
        # trust Ableton's front-end classification: drop cross-family homes
        cand = say.veto("family", cand, _family_veto(cand, ab_tags))
        cand = say.veto("noise", cand, _name_filter_veto(cand, _fn))
        if "FX" in cand and _fx_drum_leak(son_labels, ab_tags):
            cand = say.veto("fx_drum_leak", cand, cand - {"FX"})
            if not cand:
                say("fx_drum_leak", None, ["FX"])
                continue
        # a laser, an uplifter or tape noise from an FX folder that the classifier hears as FX
        # only (or not at all) isn't a pad, whatever Live's "Atmosphere" tag says
        _before = cand
        cand = say.veto("fx_folder", cand, _fx_folder_veto(cand, _canonical_of(r), r.rel_path or library_rel(r.path or "")))
        if not cand:
            say("fx_folder", None, sorted(_before))
            continue
        # keys never home in SYNTH/SUB/FX; a keys chord one-shot may home in STABS
        _keyz = False
        if cand & KEYS_EXCLUDE:
            if _is_keys(_fn, emb_n[id2row[r.id]], r.harmonicity, keys_anchors):
                _keyz = True
                n_keys += 1
                _chord = is_oneshot and not is_loop and _is_chord(
                    _fn, r.chroma_concentration, piano_min_chroma, r.harmonicity)
                _before = cand
                cand = say.veto("keys", cand, _keys_candidates(cand, True, _chord, _is_stab(
                    _fn, r.duration_s, (r.n_events or 1) <= 1)))
                if KEYS_CHORD_HOME and KEYS_CHORD_HOME in cand and KEYS_CHORD_HOME not in son_cats | ab_cats:
                    ab_cats = ab_cats | {KEYS_CHORD_HOME}      # counts as one vote
                    n_keys_chords += 1
                if not cand:
                    say("keys", None, sorted(_before))
                    continue
        _oneshot = is_oneshot and not is_loop
        # a named scratch homes in FX (its scratch band) from any one-shot category
        # (curate_config SCRATCH_NAME_RE; SCRATCHES was folded into FX)
        _scr = _oneshot and _scratch_named(_fn, r.rel_path)
        if _scr and cand & SCRATCH_FROM and SCRATCH_HOME not in misfiled.categories(
                r.path, file_hash=r.file_hash, dur=r.duration_s):
            cand = say.force("scratch", {SCRATCH_HOME})
            ab_cats = ab_cats | {SCRATCH_HOME}
            n_named_drums += 1
        # a named riser / downlifter / sweep homes in FX (not PADS, SYNTH or ACOUSTIC); a
        # file no classifier gave a shape counts as a one-shot here, and so
        # does one the classifier calls a one-shot as well as a loop, whatever Live's tag says
        if _trn and not _scr and (cand & FX_TRANSITION_FROM or _trn_acoustic):
            cand = say.force("fx_transition", {"FX"})
            ab_cats = ab_cats | {"FX"}
        # a file named as exactly one kind of drum homes in that drum category
        _dn = _drum_named_in(_fn, r.rel_path or r.path, _canonical_of(r), ab_tags) \
            if (_oneshot and not _scr) else None
        if _dn and "VOX" not in cand and cand & DRUM_NAME_FROM and _dn not in misfiled.categories(
                r.path, file_hash=r.file_hash, dur=r.duration_s):
            if cand != {_dn}:
                n_named_drums += 1
            cand = say.force("drum_name", {_dn})
            ab_cats = ab_cats | {_dn}
        # ...and one only its drum-hit folder names keeps its drum votes (_drum_folder_wins)
        elif _dfold and not _scr and set() < cand & {c for _rx, c in DRUM_NAME_RULES} < cand:
            cand = say.force("drum_folder", cand & {c for _rx, c in DRUM_NAME_RULES})
            n_named_drums += 1
        # acoustic percussion isn't a synth: a SYNTH candidate from a drum / percussion
        # folder or an acoustic-percussion pack homes in PERC; a file no
        # classifier gave a shape counts as a one-shot here
        if not is_loop and not _scr and "SYNTH" in cand and _perc_sourced(r.rel_path, _fn) \
                and "PERC" not in misfiled.categories(r.path, file_hash=r.file_hash, dur=r.duration_s):
            cand = say.force("perc_source", {"PERC"})
            ab_cats = ab_cats | {"PERC"}
        # a file named as keys isn't a drum (a "Piano Thud" is no kick, a "Piano Low 02" no tom)
        if not _dn and KEYBOARD_NAME_RE.search(_fn) and cand & KIT_CATS:
            _before = cand
            cand = say.veto("keys_named", cand, cand - KIT_CATS)
            if not cand:
                say("keys_named", None, sorted(_before))
                continue
        # STABS holds named stabs only: Sononym's stab label alone isn't enough
        if "STABS" in cand and not _stab_named(_fn):
            cand = say.veto("stabs_named", cand, cand - {"STABS"})
            if not cand:
                say("stabs_named", None, ["STABS"])
                continue
        # a short one-shot named as a chord or a stab is a stab, not a synth / bass / FX /
        # blip / pad
        # (a named riser / downlifter / sweep stays FX's, "Riser Chord", in the shapes the
        # transition rule takes)
        if not _keyz and not _dn and _is_named_stab(_fn, r.duration_s, r.n_events, is_oneshot and not is_loop) \
                and cand & STAB_CHORD_FROM and not _trn_named \
                and "STABS" not in misfiled.categories(r.path, file_hash=r.file_hash, dur=r.duration_s):
            cand = say.force("stab", (cand - STAB_CHORD_FROM) | {"STABS"}, {"STABS"})
            ab_cats = ab_cats | {"STABS"}                    # counts as one vote
            n_chord_stabs += 1
        # rated Misfiled in a category: re-home to the next-best candidate
        _mc = misfiled.categories(r.path, file_hash=r.file_hash, dur=r.duration_s)
        if _mc:
            _before = cand
            cand = say.veto("misfiled", cand, cand - _mc)
            if not cand:
                say("misfiled", None, sorted(_before))
                continue
        _rv = _name_reserved(os.path.basename(r.path or ""))
        if _rv:
            cand = say.veto("reserved", cand, cand & {_rv}, _rv)
            if not cand:
                say("reserved", None, _rv)
                continue
        sup = {c: (1 if c in son_cats else 0) + (1 if c in ab_cats else 0) for c in cand}
        votes[r.id] = dict(son_labels=son_labels, ab_tags=ab_tags,
                           son_cats=sorted(son_cats), ab_cats=sorted(ab_cats))
        for c in cand:
            support[(r.id, c)] = sup[c]
        if len(cand) > 1:
            n_multi += 1
            if son_cats and ab_cats and son_cats != ab_cats:
                n_conflict += 1
        v = emb_n[id2row[r.id]]
        homes[r.id] = max(cand, key=lambda c: (sup[c], float(v @ anchors[c]), c))
        say.home(homes[r.id], sup)

    # byte-identical copies (the same sample shipped in two packs) share one home, so the
    # same audio can't land in two categories (in-category hash dedup then keeps one)
    n_unified = _unify_twin_homes(homes, {r.id: r.file_hash for r in rows}, routes)
    log(f"Homes: {n_unified:,} duplicate copies moved to their twin's home")
    if phrases_on:
        log(f"Homes: {n_phrases:,} musical phrases routed to {PHRASES_CATEGORY}")
    log(f"Homes: {n_chord_stabs:,} chord- or stab-named one-shots routed to STABS")
    log(f"Homes: {n_named_drums:,} drum- or scratch-named one-shots routed by their name")
    log(f"Homes: {len(homes):,} samples routed; {n_multi:,} multi-candidate, "
        f"{n_conflict:,} source-conflicts resolved by support+CLAP; "
        f"{n_keys:,} keys kept out of {'/'.join(sorted(KEYS_EXCLUDE))} "
        + (f" ({n_keys_chords:,} chords offered to {KEYS_CHORD_HOME})" if KEYS_CHORD_HOME else ""))
    return homes, support, votes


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
    bpm, tempo_bpm) is a musical phrase: marked by its producer, a whole number of bars at its
    tempo, PHRASE_DUR long, and musical (not drums, FX, a voice or a sample chain)."""
    path = getattr(r, "path", None) or ""
    rel = getattr(r, "rel_path", None) or library_rel(path)
    fn = getattr(r, "filename", None) or os.path.basename(path)
    dur = getattr(r, "duration_s", None)
    if not dur or not (PHRASE_DUR[0] <= dur <= PHRASE_DUR[1]):
        return False
    if _phrase_marked(rel, fn, _is_loop_row(r)) is None:
        return False
    if PHRASE_NOT_RE.search(_phrase_near_text(rel, fn)):
        return False
    if (_is_ir(rel) or _is_preview(rel) or DEMO_PATH.search(rel)
            or WAVE_PATH_RE.search(os.path.dirname(rel)) or _pack_of(rel, path) in PACK_HOME):
        return False
    ab = _as_list(getattr(r, "ableton_tags", None))
    fams = {_AB_FAMILY[t] for t in ab if t in _AB_FAMILY}
    if _has_drum_tag(ab) or fams & {"drum", "vocal"} or fams == {"fx"}:
        return False
    son = _as_list(getattr(r, "categories", None))
    if "tonal" not in fams and son and (not any(s.startswith("Tone") for s in son)
                                        or "Tone Voice & Acapella" in son):
        return False            # Sononym hears drums, FX or a voice, and Ableton no instrument
    bpm, _src = _resolve_tempo(fn, dur, getattr(r, "bpm", None), getattr(r, "tempo_bpm", None),
                               path=path or None)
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

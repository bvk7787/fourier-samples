"""Name, tag and path rules: what a file's name, its folders, Live's tags and the classifier
say about it. The routing predicates the build uses (curate.homes.compute_homes, _select_records),
split out of curation (packs/curate/)."""
from __future__ import annotations

import json
import os
import re

from ..metadata.names import _NOTE_TOKEN, shape_scope
from ..places import library_rel
from . import packtable
from .curate_config import (
    ACOUSTIC_ABLETON_TAGS, ACOUSTIC_BAND_TAGS, ACOUSTIC_NAME_RE,
    CLASSIC_BREAK_RE, CYMBAL_CRASH_RE, CYMBAL_RIDE_RE, DRUM_ABBR_NOT_FOLDER_RE, DRUM_NAME_RULES,
    DRUM_NAME_TONAL_RE, DRUMLOOP_BASS_NAME_RE, DRUMLOOP_KEY_NAME_RE, DRUMLOOP_MUSIC_DIR_RE, FX_AB_BANDS,
    FX_FOLDER_NOT, FX_FOLDER_RE,
    FX_BANDS, FX_DRUM_SON, FX_FALL_NAME_RE, FX_RISE_NAME_RE, FX_SYNTH_SON,
    FX_TRANSITION_NAME_RE, FX_TRANSITION_NOT_RE, GENERIC_ACOUSTIC_TAGS, HAT_CLOSED_RE,
    HAT_OPEN_MIN_S, HAT_OPEN_RE, IR_PATH_RE, KEYBOARD_NAME_RE, KEYS_CHORD_HOME,
    KEYS_CHORD_MAX_DUR, KEYS_CHORD_NAME_RE, KEYS_CLAP_MARGIN, KEYS_EXCLUDE,
    KEYS_MIN_HARMONICITY, KEYS_PHRASE_NAME_RE, LOOP_FILL_DIR_RE, LOOP_FILL_RE, LOOP_FULL_RE,
    LOOP_KIT_TAGS, LOOP_LOW_FULL, LOOP_LOW_TOPS, LOOP_NO_KICK_RE, LOOP_TOPS_DIR_RE, LOOP_TOPS_RE,
    MALLET_INSTRUMENTS, MALLET_NAME_RE, NEVER_IN, ORCH_PATH_INSTRUMENT_RE,
    ORGAN_NAME_RE, PERC_SOURCE_NOT_RE, PERC_SOURCE_RE, PHRASES_CATEGORY,
    PLUCKED_NAME_RE, PREVIEW_PATH_RE, SCRATCH_NAME_EXCLUDE, SCRATCH_NAME_RE,
    STAB_CHORD_NAME_RE, STAB_MOVE_EXCLUDE, STAB_NAME_EXCLUDE, STAB_NAME_RE, STRING_NAME_RE, KEYBOARD_BANDS,
    WAVE_KIT_CYCLE_MAX_S, WAVE_MAX_DUR, WAVE_NOT_PATH_RE, WAVE_PATH_RE, WAVE_SINGLE_MAX_SAMPLES,
    WIND_NAME_RE,
    WIND_RESERVE_NOT_RE, WIND_RESERVE_NOT_TAGS, _ABBR_END,
)


def has_any_tag(ableton_tags, tagset):
    return any(t in tagset for t in ableton_tags)


def renamed_category(category, path, pins):
    """Where a rating in a retired category now points. MALLETS was folded into ACOUSTIC
    (acoustic tuned percussion) and SYNTH (synth mallets): a 4 (pins) on a synth or
    drum-machine pack's patch (an FM "Marimba") follows it to SYNTH."""
    from .curate_config import RENAMED_CATEGORIES
    new = RENAMED_CATEGORIES[category]
    if category in ("MALLETS", "BELLS") and pins and packtable.is_a(library_rel(path or ""), "synth"):
        return "SYNTH"
    return new


def pack_of(rel_path: str | None, path: str) -> str:
    """The pack a file came from: its first folder, or its second under a maker's folder (packtable), less the
    maker's own name ("Deep Kit Acme" under "Acme" is "Deep Kit")."""
    rel = rel_path or library_rel(path)
    top, *rest = [s for s in rel.split("/") if s] or ["?"]
    if not rest or not packtable.is_a(top + "/", "maker", "instruments"):
        return top
    return re.sub(rf"\s+{re.escape(top)}\b", "", rest[0], flags=re.I).strip() if packtable.is_a(top + "/", "maker") else rest[0].strip()


def as_list(v):
    if v is None:
        return []
    if isinstance(v, str):
        try:
            j = json.loads(v)
            return j if isinstance(j, list) else [v]
        except Exception:
            return [v]
    return list(v)


def labels_for(cfg):
    """The canonical labels (metadata/vocab.py) a category accepts from the classifier."""
    return list(cfg.get("labels") or ())


def canonical_of(r):
    """A row's classifier labels in the canonical vocabulary: its "canonical" field when the
    row came from metadata/rows.py, else its classes and categories mapped here."""
    canon = getattr(r, "canonical", None)
    if canon is not None:
        return set(as_list(canon))
    from ..metadata.vocab import mapping
    m = mapping("sononym")
    return ({m[("class", c)] for c in as_list(getattr(r, "classes", None)) if ("class", c) in m}
            | {m[("category", c)] for c in as_list(getattr(r, "categories", None)) if ("category", c) in m})


def classifier_votes(part, canon):
    """Categories a sample's canonical classifier labels put it in: a one-shot category
    for a one-shot with one of its labels, a gated category for any sample with one, and
    every loop category but PHRASES (routed on its own) for a loop."""
    is_oneshot, is_loop = "class.oneshot" in canon, "class.loop" in canon
    out = set()
    for cat, cfg in part.items():
        k = cfg["kind"]
        if (k == "oneshot" and is_oneshot) or k == "gated":
            if canon & set(labels_for(cfg)):
                out.add(cat)
        elif k == "loop" and is_loop and cat != PHRASES_CATEGORY:
            out.add(cat)
    return out


def _in_wave_folder(rel_path, duration):
    """Under a wavetable / single-cycle path (WAVE_PATH_RE, folders only), and not in a drum
    kit shipped there (WAVE_NOT_PATH_RE) unless it's one small cycle (WAVE_KIT_CYCLE_MAX_S)."""
    d = os.path.dirname(rel_path or "")
    if duration is None or not WAVE_PATH_RE.search(d):
        return False
    return not WAVE_NOT_PATH_RE.search(d) or duration <= WAVE_KIT_CYCLE_MAX_S


def is_wave(rel_path, duration):
    """A single-cycle waveform or wavetable frame: under a wavetable / single-cycle path
    and no longer than WAVE_MAX_DUR. Waves belong to WAVES and nowhere else."""
    return duration is not None and duration <= WAVE_MAX_DUR and _in_wave_folder(rel_path, duration)


def is_long_wavetable(rel_path, duration):
    """A wave-folder file longer than WAVE_MAX_DUR: a multi-frame wavetable for a wavetable
    synth, which a sampler plays as a frame-stepped buzz. Out of every category, like an
    impulse response."""
    return duration is not None and duration > WAVE_MAX_DUR and _in_wave_folder(rel_path, duration)


def _word_set(s):
    return {w for w in re.split(r"[^a-z0-9]+", (s or "").lower()) if w}


def _without_pack_suffix(stem, rel):
    """The name less its trailing " - " parts of two or more words that all appear in one of
    the file's folders: a pack's name repeated in its files' names ("Riser 1 - Vqx - Acme Pad
    Works" in "Acme Pad Works/...")."""
    folders = [w for w in (_word_set(f) for f in (rel or "").split("/")[:-1]) if w]
    parts = re.split(r"\s+-\s+", stem.replace("_", " "))
    while len(parts) > 1 and len(_word_set(parts[-1])) >= 2 and any(_word_set(parts[-1]) <= f for f in folders):
        parts.pop()
    return " - ".join(parts)


def is_fx_transition(name, rel=None):
    """Named as a riser / downlifter / sweep (FX_TRANSITION_NAME_RE), not a sweep pad
    (FX_TRANSITION_NOT_RE, read without a pack's name the file name repeats: a riser from a
    "Pad Works" pack is a riser)."""
    stem = os.path.splitext(os.path.basename(name or ""))[0]
    if not FX_TRANSITION_NAME_RE.search(stem):
        return False
    return not FX_TRANSITION_NOT_RE.search(stem) or not FX_TRANSITION_NOT_RE.search(_without_pack_suffix(stem, rel))


def fx_transition_shaped(is_oneshot, is_loop):
    """A shape the named-transition rule takes: a one-shot by the classifier's class (even when
    it or Live also says loop: a riser rendered at a tempo), or no shape at all."""
    return is_oneshot or not is_loop


def wave_source(rel_path):
    """Short source label for a wave: the folder under a WAVETABLES directory
    ("Vendor A - Bass Patches" -> "vendor-a"), else the pack ("Wave Pack A")."""
    segs = [x for x in (rel_path or "").split("/") if x][:-1]
    lab = None
    for i, sg in enumerate(segs):
        if sg.lower() in ("wavetables", "wave tables", "single cycles", "single cycle") and i + 1 < len(segs):
            lab = segs[i + 1]
            break
    if lab is None:
        lab = pack_of(rel_path, rel_path or "")
    words = [w for w in re.split(r"[^a-z0-9]+", lab.lower()) if w]
    return "-".join(words[:2]) or None


# a name stating its frames: "<frame size>x<frames>" ("Vqx (128x8)")
_WAVE_FRAMES_RE = re.compile(r"(?<![0-9])(\d{2,5}) ?[x\u00d7] ?(\d{1,4})(?![0-9])", re.I)


def wave_band(duration, sample_rate, filename=None):
    """'cycle' for one frame (<= WAVE_SINGLE_MAX_SAMPLES samples), 'table' for several: by
    length, or by the frames the file's name states when its length holds them ("(128x8)":
    eight 128-sample frames in 1,024 samples)."""
    if duration is None or not sample_rate:
        return "cycle"
    n = round(duration * sample_rate)
    if n > WAVE_SINGLE_MAX_SAMPLES:
        return "table"
    m = _WAVE_FRAMES_RE.search(os.path.splitext(os.path.basename(filename or ""))[0])
    if m and int(m.group(2)) > 1 and abs(n - int(m.group(1)) * int(m.group(2))) <= int(m.group(1)) // 2:
        return "table"
    return "cycle"


def cymbal_band(filename, son_labels=(), ab_tags=()):
    """'ride', 'crash' or 'cymbal': the name, then Sononym, then Ableton (CYMBAL_*_RE)."""
    stem = re.sub(r"[_\-.]+", " ", os.path.splitext(os.path.basename(filename or ""))[0])
    ride, crash = bool(CYMBAL_RIDE_RE.search(stem)), bool(CYMBAL_CRASH_RE.search(stem))
    if ride != crash:
        return "ride" if ride else "crash"
    son = set(son_labels or ())
    r2, c2 = "Perc Cymbal Rides" in son, "Perc Cymbal Crashes" in son
    if r2 != c2:
        return "ride" if r2 else "crash"
    tags = set(ab_tags or ())
    if ("Ride" in tags) != ("Crash" in tags):
        return "ride" if "Ride" in tags else "crash"
    return "cymbal"


def hat_seconds(duration, attack_ms=None, decay_ms=None):
    """How long a hat sounds: its attack plus its decay to -40 dB (Fourier's own analysis),
    within the file's length; the file's length when it has no decay. The export trims the
    silence after the sound, so a 0.1 s closed hat in a 1.4 s file plays 0.1 s."""
    if decay_ms is None:
        return duration
    s = ((attack_ms or 0.0) + decay_ms) / 1000.0
    return s if duration is None else min(duration, s)


def keyboard_band(filename, ab_tags=()):
    """A keyboard file's own kind ("electric", "organ" or "clav"), by its name, then by Live's
    tag; None for a piano."""
    stem = os.path.splitext(os.path.basename(filename or ""))[0].replace("_", " ")
    for band, rx in KEYBOARD_BANDS:
        if rx.search(stem):
            return band
    if KEYBOARD_NAME_RE.search(stem):
        return None
    tags = set(ab_tags or ())
    return next((b for b, t in (("electric", "Electric Piano"), ("organ", "Organ"), ("clav", "Clav")) if t in tags), None)


def hat_band(filename, duration, rel=None):
    """'open' or 'closed': the name decides when it says so, then the file's own folder when
    it says one of them ("Closed Hat/zq_qx005"), else the length it sounds (hat_seconds)."""
    stem = os.path.splitext(filename or "")[0]
    if HAT_OPEN_RE.search(stem):
        return "open"
    if HAT_CLOSED_RE.search(stem):
        return "closed"
    folder = os.path.basename(os.path.dirname(rel or "")).replace("_", " ")
    op, cl = bool(HAT_OPEN_RE.search(folder)), bool(HAT_CLOSED_RE.search(folder))
    if op != cl:
        return "open" if op else "closed"
    return "open" if (duration or 0.0) >= HAT_OPEN_MIN_S else "closed"


def fx_band(son_labels, ab_tags, filename=None, rel_path=None):
    """'scratch' for a file named as a turntable scratch (SCRATCHES folded into FX), else
    the source library's FX type (first Sononym XFX label, else an Ableton FX tag). With
    neither: 'synth' when Sononym hears it as pitched (a lead / bass / blip / zap), else
    'misc', which _resolve_misc_fx places by CLAP."""
    if filename and scratch_named(filename, rel_path):
        return "scratch"
    if filename:
        stem = re.sub(r"[_\-.]+", " ", os.path.splitext(os.path.basename(filename))[0])
        up, down = bool(FX_RISE_NAME_RE.search(stem)), bool(FX_FALL_NAME_RE.search(stem))
        if up != down:
            return "riser" if up else "downlifter"      # the name says which way it goes
    for lab in son_labels or ():
        for key, band in FX_BANDS:
            if key in lab:
                return band
    for t in ab_tags or ():
        if t in FX_AB_BANDS:
            return FX_AB_BANDS[t]
    if any(lab.startswith(FX_SYNTH_SON) for lab in son_labels or ()):
        return "synth"
    return "misc"


def fx_drum_leak(son_labels, ab_tags):
    """A kit drum (by Sononym) whose only FX evidence is Ableton's catch-all "Sound FX"."""
    son = list(son_labels or ())
    return (bool(set(son) & set(FX_DRUM_SON)) and not any("XFX" in lab for lab in son)
            and not any(t in FX_AB_BANDS for t in ab_tags or ()))


def mallet_label(name, ab_tags=()):
    """Tuned-percussion instrument a file names ("Xylophone A4" -> "xylophone"); a
    "Synth Mallets"-tagged file is a synth-mallet. None if it names none."""
    if "Synth Mallets" in (ab_tags or ()):
        return "synth-mallet"
    for rx, lab in MALLET_INSTRUMENTS:
        if rx.search(name or ""):
            return lab
    return None


def acoustic_tagged(ab_tags, name, rel, tags=None):
    """Ableton places the file with an acoustic instrument: a specific tag (Cello, Harp,
    Acoustic Guitar, ...) or a catch-all one (Misc Plucked, ...) backed by the name or pack."""
    tags = ACOUSTIC_ABLETON_TAGS if tags is None else tags
    hit = [t for t in ab_tags or () if t in tags]
    if any(t not in GENERIC_ACOUSTIC_TAGS for t in hit):
        return True
    return bool(hit) and bool(ACOUSTIC_NAME_RE.search(name or "") or packtable.is_a(rel, "orchestra", "struck"))


def loop_band(filename, ab_tags, rel=None, low=None):
    """A style's name for a pack of its loops (packtable), 'classic' for the classic breaks (CLASSIC_BREAK_RE, or their pack), 'fills' for
    a loop named a fill, 'tops' for hat / percussion loops (layer them over a break), else 'full'. low: the share of its energy
    where a kick is, or None when it can't be read. It decides between tops and full where it's clear (LOOP_LOW_TOPS)."""
    stem = os.path.splitext(filename or "")[0]
    style = packtable.says(rel, "style")
    if style and not (LOOP_TOPS_RE.search(stem) and not LOOP_FULL_RE.search(stem)):
        return style                        # (one named for its hats or percussion is a top all the same)
    if CLASSIC_BREAK_RE.search(stem) or packtable.is_a(rel, "classic breaks"):
        return "classic"
    folder = os.path.basename(os.path.dirname(rel or ""))
    said = _said_band(stem, ab_tags, folder)
    if said != "tops" and (LOOP_FILL_RE.search(stem) or LOOP_FILL_DIR_RE.fullmatch(folder)):
        return "fills"
    if low is not None and not LOOP_LOW_TOPS <= low <= LOOP_LOW_FULL:
        return "tops" if low < LOOP_LOW_TOPS else "full"
    return said


def _said_band(stem, ab_tags, folder):
    """'tops' or 'full', by a loop's name, its folder and Ableton's tags."""
    if LOOP_NO_KICK_RE.search(stem) or LOOP_TOPS_DIR_RE.search(folder) or LOOP_TOPS_RE.search(stem) and not LOOP_FULL_RE.search(stem):
        return "tops"
    if LOOP_FULL_RE.search(stem):
        return "full"
    tags = set(ab_tags or ())
    if tags & set(LOOP_KIT_TAGS):
        return "full"
    if tags & {"Closed Hihat", "Open Hihat", "Shaker", "Tambourine", "Conga", "Bongo", "Ride",
               "Cabasa", "Timbale", "Cowbell", "Wood", "Woodblock", "Guiro"}:
        return "tops"
    return "full"


def acoustic_band(filename, ab_tags=(), pack=None, rel=None):
    """ACOUSTIC's band: 'mallet' (tuned percussion, timpani, gong), 'plucked', 'wind'
    (woodwind, brass, reeds) or 'string' (bowed and orchestral strings). The name
    decides first, then an orchestra's instrument folder (orch_path), then Ableton's
    instrument tag, then the pack."""
    stem = os.path.splitext(filename or "")[0]
    tags = set(ab_tags or ())
    if is_mallet_named(stem) or re.search(r"(?<![a-z])(timpani|gong)(?![a-z])", stem, re.I):
        return "mallet"
    if is_plucked(stem):
        return "plucked"
    op = orch_path(rel)
    if op:
        return "plucked" if op[1] == "harp" else ("string" if op[0] == "strings" else "wind")
    if WIND_NAME_RE.search(stem):
        return "wind"
    if STRING_NAME_RE.search(stem):
        return "string"
    for band in ("mallet", "plucked", "wind", "string"):
        if tags & ACOUSTIC_BAND_TAGS[band]:
            return band
    if packtable.is_a(rel, "struck"):
        return "mallet"
    pk = (pack or "").lower()
    if "brass" in pk or "woodwind" in pk:
        return "wind"
    return "string"


# ---------------------------------------------------------------------------
# Keys (piano / e-piano / clav) routing -- see curate_config KEYS_*
# ---------------------------------------------------------------------------
def is_plucked(name):
    """A plucked-string one-shot by name (guitar, zither, lyre, ...), not a synth patch."""
    return bool(PLUCKED_NAME_RE.search(name or "")) and "synth" not in (name or "").lower()


def is_synth_tagged(ab_tags):
    """Ableton calls it a synth voice ("Synth Mallets", "Synth Keys", ...)."""
    return any(t.startswith("Synth ") for t in ab_tags or ())


def is_mallet_named(name):
    """Tuned percussion by name (xylophone, kalimba, church bell, ...), not a synth / FM patch."""
    nl = (name or "").lower()
    return bool(MALLET_NAME_RE.search(nl)) and "synth" not in nl and not re.search(r"(?<![a-z])fm(?![a-z])", nl)


def is_acoustic_named(name, ab_tags=()):
    """A one-shot whose name makes it ACOUSTIC's: a plucked string or tuned percussion,
    unless Ableton calls it a synth voice."""
    return (is_plucked(name) or is_mallet_named(name)) and not is_synth_tagged(ab_tags)


def is_organ_named(name):
    """An organ by name (ORGAN_NAME_RE), not an organ stab (those are STABS')."""
    stem = os.path.splitext(os.path.basename(name or ""))[0]
    return bool(ORGAN_NAME_RE.search(stem)) and not stab_named(stem)


def is_wind_named(name, ab_tags=()):
    """A one-shot named as a wind or brass instrument (WIND_NAME_RE): not an air horn,
    whistle or FX (WIND_RESERVE_NOT_RE), a stab, or a synth patch."""
    stem = os.path.splitext(os.path.basename(name or ""))[0]
    tags = set(ab_tags or ())
    return (bool(WIND_NAME_RE.search(stem)) and not WIND_RESERVE_NOT_RE.search(stem)
            and not stab_named(stem) and not is_synth_tagged(ab_tags)
            and not tags & set(WIND_RESERVE_NOT_TAGS))


def perc_sourced(rel_path, name):
    """A file from a drum / percussion folder or an acoustic-percussion pack (PERC_SOURCE_RE, packtable)
    whose name doesn't say synth: a SYNTH candidate so sourced is PERC's."""
    rel = library_rel(rel_path or "")
    return (bool(PERC_SOURCE_RE.search("/" + rel)) or packtable.is_a(rel, "percussion")) and not PERC_SOURCE_NOT_RE.search(os.path.basename(name or ""))


def orch_path(rel_path):
    """(section, instrument) for a file under a folder the packs table calls an orchestra's strings, brass or
    woodwinds, in its instrument's own folder there, e.g. ("brass", "trombone"); None elsewhere."""
    rel = library_rel(rel_path or "")
    for row in [row for row in packtable.rows(rel) if row.get("is")][:1]:
        section = next((s for s in ("strings", "brass", "woodwinds") if s in packtable.listed(row["is"])), None)
        instrument, _, name = rel[len(row["folder"].strip("/ ")) + 1:].partition("/")
        if section and name:
            inst = ORCH_PATH_INSTRUMENT_RE.search(instrument)
            return section, inst.group(0).lower() if inst else None
    return None


def acoustic_reserved(name, ab_tags=(), rel_path=None):
    """A one-shot that is ACOUSTIC's whatever else votes for it: a named plucked string or
    tuned percussion (is_acoustic_named), a named wind / brass instrument, or an
    orchestral instrument by folder (orch_path)."""
    return (is_acoustic_named(name, ab_tags) or is_wind_named(name, ab_tags)
            or orch_path(rel_path) is not None)


def plucked_label(name):
    """Instrument word for a plucked-string file ("Cigar Box C2" -> "cigar-box")."""
    m = PLUCKED_NAME_RE.search(name or "")
    return re.sub(r"[^a-z0-9]+", "-", m.group(0).lower()).strip("-") if m else None


def is_keys(name, vec, harmonicity, anchors):
    """A piano / e-piano / clav sample: named as keys, or CLAP puts it with PIANO's
    anchors by KEYS_CLAP_MARGIN and it is clearly pitched (so a paper scrunch or a ride
    that CLAP half-hears as piano stays put)."""
    if KEYBOARD_NAME_RE.search(name or ""):
        return True
    if vec is None or anchors is None:
        return False
    pa, pn = anchors
    a, n = float(vec @ pa), float(vec @ pn)
    return a - n >= KEYS_CLAP_MARGIN and (harmonicity or 0.0) >= KEYS_MIN_HARMONICITY


def is_chord(name, chroma, min_chroma, harmonicity=1.0):
    """A chord rather than a single note: named as one, or pitched but with chroma too
    spread for one pitch (below the single-note threshold PIANO uses). Unpitched
    sounds (a piano thud or rattle) also have spread chroma, so that test needs a
    clearly pitched sample."""
    if KEYS_CHORD_NAME_RE.search(os.path.splitext(name or "")[0]):
        return True
    return (chroma is not None and chroma < min_chroma
            and (harmonicity or 0.0) >= KEYS_MIN_HARMONICITY)


def is_stab(name, duration, single_event):
    """A chord one-shot short and unmetered enough to be a stab (not a progression,
    a bpm-named phrase or a long keys pad)."""
    return (single_event and (duration is None or duration <= KEYS_CHORD_MAX_DUR)
            and not KEYS_PHRASE_NAME_RE.search(name or ""))


def stab_named(name):
    """Named as a stab: a chord (STAB_CHORD_NAME_RE) or a stab / tonal hit (STAB_NAME_RE),
    with no drum word (STAB_NAME_EXCLUDE). What STABS may hold."""
    stem = os.path.splitext(os.path.basename(name or ""))[0]
    return bool((STAB_CHORD_NAME_RE.search(stem) or STAB_NAME_RE.search(stem))
                and not STAB_NAME_EXCLUDE.search(stem))


def is_named_stab(name, duration, n_events, oneshot=True):
    """A short single-hit one-shot that belongs in STABS by its name: a chord, or a stab /
    tonal hit that isn't a bass or vocal stab (SUB's and VOX's)."""
    stem = os.path.splitext(os.path.basename(name or ""))[0]
    if not (oneshot and stab_named(stem) and is_stab(stem, duration, (n_events or 1) <= 1)):
        return False
    return bool(STAB_CHORD_NAME_RE.search(stem)) or not STAB_MOVE_EXCLUDE.search(stem)


def scratch_named(name, rel_path=None):
    """Named as a turntable scratch (the file, or the folder it sits in), not a scratchy
    texture or a drum (SCRATCH_NAME_RE / SCRATCH_NAME_EXCLUDE)."""
    stem = os.path.splitext(os.path.basename(name or ""))[0]
    folder = os.path.basename(os.path.dirname(rel_path or ""))
    if SCRATCH_NAME_EXCLUDE.search(stem):
        return False
    return bool(SCRATCH_NAME_RE.search(stem) or (folder and SCRATCH_NAME_RE.search(folder)))


def drum_named(name):
    """The drum category a filename names, when it names exactly one kind (DRUM_NAME_RULES);
    None for no drum word or two kinds ("Kick Snare")."""
    stem = os.path.splitext(os.path.basename(name or ""))[0].replace("_", " ")
    hits = {cat for rx, cat in DRUM_NAME_RULES if rx.search(stem)}
    if hits == {"HATS", "CYMBALS"}:
        return "HATS" if re.search(r"hi-?hat|hihat|(?<![a-z])hat(?![a-z])|(?<![a-z])(?:hh|ch)" + _ABBR_END
                                   + r"|(?<![a-z+])oh" + _ABBR_END, stem, re.I) else "CYMBALS"
    return next(iter(hits)) if len(hits) == 1 else None


def _drum_named_first(text, canon=None, ab_tags=None):
    """For a folder naming several kinds of drum ("Kick (snare rattle)"): the one the
    classifier's labels or Live's tags single out among them, else the one named first."""
    stem = (text or "").replace("_", " ")
    at = {}
    for rx, cat in DRUM_NAME_RULES:
        m = rx.search(stem)
        if m and (cat not in at or m.start() < at[cat]):
            at[cat] = m.start()
    if len(at) < 2:
        return None
    from .curate_config import ABLETON_TAGS_BY_CATEGORY, CATEGORIES
    part = {c: cfg for c, cfg in CATEGORIES.items() if c in at}
    tags = set(ab_tags or ())
    said = (classifier_votes(part, set(canon or ())) | {
        c for c in part if tags & set(ABLETON_TAGS_BY_CATEGORY.get(c, ()))}) & set(at)
    if len(said) == 1:
        return next(iter(said))
    return min(at, key=lambda c: (at[c], c))


def drum_name_wins(name, canon, ab_tags, rel=None):
    """The drum category a one-shot's name names (drum_named_in) when a classifier also files
    it with a drum (a DRUM_NAME_RULES category, by its canonical labels or Live's tags) and
    not with VOX, else None. Such a file is the drum rule's, ahead of the acoustic and organ
    reservations (a "Bell Kick 3", a "Brass Rim 2", an organ maker's drum machine "Snare"),
    except in an orchestra library's section folders (orch_path)."""
    dn = drum_named_in(name, rel, canon, ab_tags)
    if not dn or orch_path(rel) is not None:
        return None
    from .curate_config import ABLETON_TAGS_BY_CATEGORY, CATEGORIES
    part = {c: cfg for c, cfg in CATEGORIES.items() if cfg["kind"] in ("oneshot", "loop", "gated")}
    tags = set(ab_tags or ())
    votes = classifier_votes(part, set(canon or ())) | {
        c for c in part if tags & set(ABLETON_TAGS_BY_CATEGORY.get(c, ()))}
    return dn if votes & {cat for _rx, cat in DRUM_NAME_RULES} and "VOX" not in votes else None


def drum_folder_wins(name, canon, ab_tags, rel=None):
    """The drum category a classifier files a one-shot with (a DRUM_NAME_RULES category, by
    its canonical labels or Live's tags; the one more of them say) when its folder names drum
    hits (DRUM_HITS_FOLDER_RE, read as shape_scope has it) and its name names neither a drum
    (drum_name_wins' case) nor an instrument (ACOUSTIC_NAME_RE, keys, organ), and not with
    VOX: a numbered "017" in a "Drum Hits" folder is a drum, whatever Live's "Timpani" says,
    ahead of the acoustic and organ reservations. None elsewhere, and in an orchestra
    library's section folders (orch_path)."""
    from .curate_config import ABLETON_TAGS_BY_CATEGORY, CATEGORIES, DRUM_HITS_FOLDER_RE
    folder = re.sub(r"[_-]+", " ", shape_scope(rel or "")[1]).strip()
    if not folder or not DRUM_HITS_FOLDER_RE.search(folder) or orch_path(rel) is not None:
        return None
    stem = os.path.splitext(os.path.basename(name or ""))[0]
    if drum_named(stem) or ACOUSTIC_NAME_RE.search(stem) or KEYBOARD_NAME_RE.search(stem) \
            or ORGAN_NAME_RE.search(stem):
        return None
    part = {c: cfg for c, cfg in CATEGORIES.items() if cfg["kind"] in ("oneshot", "loop", "gated")}
    tags = set(ab_tags or ())
    son = classifier_votes(part, set(canon or ()))
    ab = {c for c in part if tags & set(ABLETON_TAGS_BY_CATEGORY.get(c, ()))}
    drums = (son | ab) & {cat for _rx, cat in DRUM_NAME_RULES}
    if not drums or "VOX" in son | ab:
        return None
    return max(sorted(drums), key=lambda c: ((c in son) + (c in ab), c in son))


# a release, pedal or noise take's word in a name ("Qzv_rel_rr1_B3", "Qzv_PedOff_002"); a
# folder that holds only such takes ("Releases", "Rel", "Key Off", "Mechanical Noises"); and a
# folder that may hold them or notes ("Pedal": an organ's pedal division; "Noise": a synth's
# noise patches), whose takes are noises only when far under the notes beside it
# (curate.guards._quiet_release)
_RELEASE_WORD_RE = re.compile(r"(?<![a-z])(?:rel|releases?|ped|pedals?|key ?offs?|noises?)(?![a-z])", re.I)
_RELEASE_DIR_RE = re.compile(r"^(?:key ?)?(?:rels?|releases?|release samples|key ?offs?|mech(?:anical)?"
                             r"(?: noises?)?)$", re.I)
_PEDAL_NOISE_DIR_RE = re.compile(r"^(?:key ?)?(?:peds?|pedals?|noises?)$", re.I)


def _key_stem(name) -> str:
    stem = os.path.splitext(os.path.basename(name or ""))[0]
    return re.sub(r"[_-]+", " ", re.sub(r"(?<=[a-z])(?=[A-Z])", " ", stem))


def release_worded(name) -> bool:
    """The name has a release, pedal or noise word (_RELEASE_WORD_RE), read as key_noise_named does."""
    return bool(_RELEASE_WORD_RE.search(_key_stem(name)))


def pedal_noise_dir(rel):
    """How many folders up from a file of `rel` its nearest "Pedal" or "Noise" folder is
    (_PEDAL_NOISE_DIR_RE: 1 for its own folder), or None: the folder above that one holds the
    notes a take in it is measured against (curate.guards._quiet_release)."""
    parts = str(rel or "").replace("\\", "/").split("/")[:-1]
    for i in range(len(parts) - 1, -1, -1):
        if _PEDAL_NOISE_DIR_RE.match(parts[i].strip()):
            return len(parts) - i
    return None


def key_noise_named(name, rel=None) -> bool:
    """Named as a key or pedal noise a sampled instrument records beside its notes
    (KEY_NOISE_NAME_RE: "Key Release", "Key Press", a pedal's noise), read with CamelCase and
    "_" / "-" as spaces; or, with its library path `rel`, a release, pedal or noise take
    (release_worded: "Qzv_rel_rr1_B3") in a folder that holds only such takes ("Releases",
    "Key Off"). A note's release take beside the notes ("Vqx G4 rel") stays a note, and so
    does a take in a "Pedal" or "Noise" folder (an organ's pedal notes, a synth's noise
    patch) unless it's far under the notes beside that folder (curate.guards._quiet_release)."""
    from .curate_config import KEY_NOISE_NAME_RE
    if KEY_NOISE_NAME_RE.search(_key_stem(name)):
        return True
    if rel and release_worded(name):
        return any(_RELEASE_DIR_RE.match(f.strip()) for f in str(rel).replace("\\", "/").split("/")[:-1])
    return False


# a two-letter drum abbreviation, "_" and a letters+digits code opening a name: a pack's prefix
# ("sd_qz030"), and the abbreviations alone (what a name says with them blanked out)
_DRUM_PREFIX_RE = re.compile(r"^(?:bds?|sd|hh|ch|oh|cy)_[a-z]+\d+(?![a-z])", re.I)
_DRUM_ABBR_RE = re.compile(r"(?<![a-z+])(?:bds?|sd|snrs?|hh|ch|oh|cy)" + _ABBR_END, re.I)


def _not_drum_votes(canon, ab_tags) -> bool:
    """Live's tags and the classifier's labels both put a one-shot somewhere, and neither
    with the drums (a DRUM_NAME_RULES category)."""
    from .curate_config import ABLETON_TAGS_BY_CATEGORY, CATEGORIES
    part = {c: cfg for c, cfg in CATEGORIES.items() if cfg["kind"] in ("oneshot", "loop", "gated")}
    tags = set(ab_tags or ())
    son = classifier_votes(part, set(canon or ()))
    ab = {c for c in part if tags & set(ABLETON_TAGS_BY_CATEGORY.get(c, ()))}
    return bool(son) and bool(ab) and not (son | ab) & {cat for _rx, cat in DRUM_NAME_RULES}


def drum_named_in(name, rel=None, canon=None, ab_tags=None):
    """drum_named, read with the file's folder and, given them, its classifier labels and
    Live's tags (DRUM_NAME_FROM's notes): a pack's prefix ("sd_qz030") yields to a folder
    that names a drum; a drum named only by an abbreviation in a folder named for voices
    (DRUM_ABBR_NOT_FOLDER_RE) is none; a drum word beside a tonal sound's word
    (DRUM_NAME_TONAL_RE) is none when the name carries a note, or when both classifiers speak
    and neither says drum."""
    dn = drum_named(name)
    if not dn:
        return dn
    base = os.path.splitext(os.path.basename(name or ""))[0]
    stem = base.replace("_", " ")
    folder = shape_scope(rel)[1] if rel else ""
    if folder and _DRUM_PREFIX_RE.match(base):
        fd = drum_named(folder) or _drum_named_first(folder, canon, ab_tags)
        if fd:
            return fd
    if folder and DRUM_ABBR_NOT_FOLDER_RE.search(folder) and drum_named(_DRUM_ABBR_RE.sub(" ", stem)) is None:
        return None
    rest = stem
    for rx, _cat in DRUM_NAME_RULES:
        rest = rx.sub(" ", rest)
    if DRUM_NAME_TONAL_RE.search(rest):
        if _NOTE_TOKEN.search(stem) or _not_drum_votes(canon, ab_tags):
            return None
    return dn


def keys_candidates(cand, keys, chord, single_event):
    """Candidate homes for a keys sample: never KEYS_EXCLUDE; a chord stab may also
    home in KEYS_CHORD_HOME."""
    if not keys:
        return cand
    out = set(cand) - KEYS_EXCLUDE
    if KEYS_CHORD_HOME and chord and single_event:
        out.add(KEYS_CHORD_HOME)
    return out


def acoustic_label(d, tags):
    """Instrument word for an ACOUSTIC record: a specific Ableton tag (Cello, Harp, ...),
    else the plucked string its name says, else a catch-all tag (Misc Plucked)."""
    op = orch_path(d.get("path"))
    if op and op[1]:
        return op[1]                 # the orchestra folder beats Ableton's guess ("Piano" on a trombone)
    ab = [t for t in d.get("ab", []) if t in tags]
    spec = [t for t in ab if t not in GENERIC_ACOUSTIC_TAGS]
    return spec[0] if spec else (d.get("plk") or (ab[0] if ab else None))


_DRUM_FOLDER_RE = re.compile(r"(?<![a-z])(?:drums?|percussion|percs?|breaks?|breakbeats?|beats?|grooves?)(?![a-z])",
                             re.I)


def style_excluded(rel, ex):
    """What a style exclusion (DRUMLOOP_STYLE_EXCLUDE) matched in a loop's path, or None when
    nothing did or it doesn't hold: the loop's name, its folder or the folder above says drums
    (DRUMLOOP_STYLE_SPARE_RE) and neither they nor a word the exclusion matched name a sound
    that isn't drums (DRUMLOOP_STYLE_CONTENT_RE)."""
    from .curate_config import DRUMLOOP_STYLE_CONTENT_RE, DRUMLOOP_STYLE_SPARE_RE
    hits = [m.group(0) for m in ex.finditer(rel or "")]
    if not hits:
        return None
    segs = [x for x in (rel or "").split("/") if x]
    near = " / ".join(segs[-3:-1] + [os.path.splitext(segs[-1])[0]] if segs else [])
    near = re.sub(r"[_-]+", " ", near)
    if DRUMLOOP_STYLE_SPARE_RE.search(near) and not DRUMLOOP_STYLE_CONTENT_RE.search(near) \
            and not any(DRUMLOOP_STYLE_CONTENT_RE.search(re.sub(r"[_-]+", " ", h)) for h in hits):
        return None
    return hits[0]


def not_drum_loop(rel) -> bool:
    """A loop that is no drum loop whatever Live's tag says (DRUMLOOP_MUSIC_DIR_RE's notes):
    its name says a key and a bass, or its folder holds bass, music or synth loops and its
    name says either, or its folder is an FX folder that, with the one above it, names no
    drums. Genre names ("Drum & Bass") aren't read."""
    from .curate_config import PHRASE_GENRE_RE
    name, folder = shape_scope(rel or "")
    stem = PHRASE_GENRE_RE.sub(" ", os.path.splitext(name)[0].replace("_", " "))
    dirs = [d for d in (rel or "").split("/")[:-1] if d]
    above = dirs[dirs.index(folder) - 1] if folder in dirs and dirs.index(folder) > 0 else ""
    folder, above = (PHRASE_GENRE_RE.sub(" ", f.replace("_", " ")) for f in (folder, above))
    key, bass = DRUMLOOP_KEY_NAME_RE.search(stem), DRUMLOOP_BASS_NAME_RE.search(stem)
    if (key and bass) or ((key or bass) and DRUMLOOP_MUSIC_DIR_RE.search(folder)):
        return True
    # ("Drum Loops/Risers" holds drum builds)
    return bool(FX_FOLDER_RE.search(folder)) and not _DRUM_FOLDER_RE.search(f"{above}/{folder}")


def fx_folder_veto(cand, canon, rel):
    """Candidates less FX_FOLDER_NOT (PADS) for a file under an FX folder (FX_FOLDER_RE) that
    the classifier labels FX only, or not at all (a laser, an uplifter, tape noise Live tags
    "Atmosphere"); an atmosphere it hears as a pad keeps them."""
    if not cand & FX_FOLDER_NOT:
        return cand
    labels = {c for c in (canon or ()) if not c.startswith("class.")}
    folders = [f.replace("_", " ") for f in (rel or "").split("/")[:-1]]
    if any(not c.startswith("fx.") for c in labels) or not any(FX_FOLDER_RE.search(f) for f in folders):
        return cand
    return cand - FX_FOLDER_NOT


def is_ir(rel_path, path=None):
    """A reverb impulse response, by the folder it sits in (IR_PATH_RE)."""
    rel = rel_path or library_rel(path or "")
    return bool(IR_PATH_RE.search(rel))


def is_preview(rel_path, path=None):
    """A preset or kit preview render (PREVIEW_PATH_RE)."""
    rel = rel_path or library_rel(path or "")
    return bool(PREVIEW_PATH_RE.search(rel))


def never_here(category, rel, ab_tags=()):
    """Whether the packs table keeps a file's folder out of this category, or NEVER_IN its words: a regex that
    reads the library path, then Live's tags in brackets ("Acme/Horns/Qzv 01.wav [Brass Ensemble]")."""
    return category in barred_from(rel, ab_tags)


def barred_from(rel, ab_tags=()) -> set:
    """Every category the packs table or NEVER_IN keeps a file out of."""
    from .curate_config import CATEGORIES
    said = f"{rel} [{', '.join(ab_tags or ())}]"
    out = packtable.never(rel) | {c for c, rx in NEVER_IN.items() if re.search(rx, said, re.I)}
    return set(CATEGORIES) if out & {"all", "*"} else out


def longest(category) -> float:
    """The longest source this category takes, in seconds (limits.MAX_SECONDS); any for one that cuts
    its files (an added category's `cut_to`)."""
    from .curate_config import CATEGORIES
    from .limits import MAX_SECONDS
    return float("inf") if CATEGORIES.get(category, {}).get("cut_to") else MAX_SECONDS


def claimed_by(rel, ab_tags=(), dur=None):
    """The added category that claims a file (its engine's `claims`), or None. `match` (or the packs table's `in`) and
    `unless` are regexes read as NEVER_IN's are, `min_s` and `max_s` its length in seconds."""
    from .curate_config import CATEGORIES
    home, never = packtable.says(rel, "in"), packtable.never(rel)
    for category, cfg in CATEGORIES.items():
        c = cfg.get("claims")
        if not c or category in never or home not in (None, category) or (c.get("min_s") and (dur or 0) < c["min_s"]) or (c.get("max_s") and (dur or 0) > c["max_s"]):
            continue
        said = f"{rel} [{', '.join(ab_tags or ())}]"
        if (home == category or re.search(c["match"], said, re.I)) and not (c.get("unless") and re.search(c["unless"], said, re.I)):
            return category
    return None


def pack_home(rel, ab_tags=(), dur=None):
    """The one category the packs table sends a file to, or None: an added category only has the files it claims."""
    from .curate_config import CATEGORIES
    home = packtable.says(rel, "in")
    return home if not home or not CATEGORIES.get(home, {}).get("claims") or claimed_by(rel, ab_tags, dur) == home else None


def is_loop_row(r):
    """True if Sononym or Ableton classes the sample as a loop."""
    return any("Loop" in c for c in as_list(getattr(r, "classes", None))) or \
        "Loop" in as_list(getattr(r, "ableton_tags", None))

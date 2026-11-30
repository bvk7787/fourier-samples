"""The guards a category's candidates pass on top of routing.

The pitch window (_note_window: a confidently read note outside it leaves), the sample-chain
guard (_is_sample_chain: several sounds laid end to end), the mislabeled-loop guard
(_is_mislabeled_loop: a loop classed as a one-shot) and the release-noise guard
(_quiet_release: a key's or damper's noise far under its folder's notes).
"""
from __future__ import annotations

import os
from collections import defaultdict

import numpy as np

from ..naming import MELODIC_CATS
from ..rules import _pedal_noise_dir, _release_worded


# Pitch windows (MIDI note) for pitched categories: a confidently-detected note
# outside the window is dropped. Very high notes read as piercing ~kHz whistles
# (a B7 = 107 triangle is ~3950 Hz), and sub-bass shouldn't sit in lead territory.
# Applies to MELODIC_CATS + instrument kinds; per-category overridable via cfg
# note_min / note_max. Fires on Sononym's note when its confidence > NOTE_CONF, else on
# pYIN's (Fourier's own analysis, sample_features.own_root_midi) when there is one.
NOTE_CONF = 0.4
NOTE_WINDOW_DEFAULT = (24, 96)    # C1..C7
NOTE_WINDOW = {
    "SUB": (12, 64),      # C0..E4 -- it's bass, not a lead
    "SYNTH": (24, 96),    # C1..C7
    "STABS": (24, 96),
    "PADS": (24, 93),     # C1..A6
    "VOX": (36, 96),      # C2..C7
    "PIANO": (21, 100),   # A0..E7
    "ACOUSTIC": (24, 100),
}

# Mislabeled-loop guard: a loop Sononym mis-classed as OneShot leaks into a
# percussion hit folder and breaks slot-locked play (p-lock/LFO per step). Ableton
# tags the structural axis directly (Loop / Drum Loop), and onset count corroborates.
# Tight-transient drums drop on either signal; hand percussion (resonant single-hit
# articulations that Ableton sometimes mis-tags Loop) require BOTH. Per-category
# overridable via cfg loop_guard ("tag_or_onset" | "tag_and_onset" | False).
ABLETON_LOOP_TAGS = ("Loop", "Drum Loop")
LOOP_GUARD_ONSET = 7
LOOP_GUARD_TAG_OR_ONSET = {"KICKS", "SNARES", "HATS", "CLAPS"}
LOOP_GUARD_TAG_AND_ONSET = {"TOMS", "PERC", "CYMBALS"}


def _window_note(r):
    """The note a pitch window judges a sample by: Sononym's when its confidence clears
    NOTE_CONF, else pYIN's root (Fourier's own analysis, `own_root_midi`), else None."""
    bn, conf = getattr(r, "base_note", None), getattr(r, "base_note_confidence", None)
    if bn is not None and conf is not None and conf > NOTE_CONF:
        return bn
    return getattr(r, "own_root_midi", None)


def _note_window(category, cfg):
    """(note_min, note_max) MIDI window for this category, or (None, None) if it's
    not pitch-gated. Explicit cfg note_min/note_max win; otherwise pitched categories
    (MELODIC_CATS + instrument kind) get NOTE_WINDOW[cat] or NOTE_WINDOW_DEFAULT."""
    if cfg.get("note_min") is not None or cfg.get("note_max") is not None:
        return cfg.get("note_min"), cfg.get("note_max")
    if category in MELODIC_CATS or cfg.get("kind") == "instrument":
        return NOTE_WINDOW.get(category, NOTE_WINDOW_DEFAULT)
    return None, None


# Sample-chain guard: a "one-shot" that is really several events laid end to end (a
# velocity ladder, a note ladder, round robins) -- see analysis/events.py and
# `fourier tools analyze --only events`. strict: two or more loud, silence-separated events that are
# not a decaying echo. regular: three or more on a near-fixed grid (spacing CV <
# CHAIN_REGULAR_CV), so a performed phrase (a rap verse, an FX sequence) survives but a
# chain doesn't. Categories where multi-event content IS the sound (loops, field recordings,
# scratches, blips/morse) are off. Per-category overridable via cfg chain_guard.
CHAIN_GUARD_STRICT = {"KICKS", "SNARES", "HATS", "CLAPS", "TOMS", "PERC", "CYMBALS",
                      "SUB", "SYNTH", "STABS", "PADS", "PIANO", "ACOUSTIC"}
CHAIN_GUARD_REGULAR = {"VOX", "FX"}
CHAIN_REGULAR_CV = 0.2


def _chain_guard_mode(category, cfg):
    """"strict" | "regular" | None for this category (cfg chain_guard overrides)."""
    m = cfg.get("chain_guard", "default")
    if m != "default":
        return m or None
    if category in CHAIN_GUARD_STRICT:
        return "strict"
    if category in CHAIN_GUARD_REGULAR:
        return "regular"
    return None


def _is_sample_chain(mode, n_events, regularity, echo):
    """True if the event profile says this file is several sounds, not one. Files not
    yet profiled (n_events None) pass."""
    if not mode or n_events is None or echo:
        return False
    if mode == "strict":
        return n_events >= 2
    if mode == "regular":
        return n_events >= 3 and regularity is not None and regularity < CHAIN_REGULAR_CV
    return False


def _loop_guard_mode(category, cfg):
    """Return the mislabeled-loop guard mode for this category, or None if off.
    cfg loop_guard overrides: a mode string, or False/None to disable."""
    m = cfg.get("loop_guard", "default")
    if m != "default":
        return m or None
    if category in LOOP_GUARD_TAG_OR_ONSET:
        return "tag_or_onset"
    if category in LOOP_GUARD_TAG_AND_ONSET:
        return "tag_and_onset"
    return None


def _is_mislabeled_loop(mode, ableton_tags, onset_count, bpm_reliable):
    """True if this hit-folder candidate is really a loop. tag_or_onset: an Ableton
    Loop/Drum Loop tag, OR many onsets with a reliable tempo. tag_and_onset: an
    Ableton loop tag AND many onsets (so resonant single-hit perc articulations that
    Ableton mis-tags Loop survive)."""
    if not mode:
        return False
    is_loop_tag = any(t in ABLETON_LOOP_TAGS for t in ableton_tags)
    hot = onset_count >= LOOP_GUARD_ONSET
    if mode == "tag_or_onset":
        return is_loop_tag or (hot and bool(bpm_reliable))
    if mode == "tag_and_onset":
        return is_loop_tag and hot
    return False


# a release take this far under its folder's notes (mean RMS) is a key's or damper's noise
RELEASE_QUIET_DB = 20.0


def _folder_note_rms(rows) -> dict:
    """{folder: median mean RMS of its files without a release word}, for folders with 3 or
    more such files (_quiet_release)."""
    by = defaultdict(list)
    for r in rows:
        v = getattr(r, "rms_mean", None)
        if v and v > 0 and not _release_worded(r.filename):
            by[os.path.dirname(r.path or "")].append(float(v))
    return {k: float(np.median(v)) for k, v in by.items() if len(v) >= 3}


def _quiet_release(r, note_rms, rel=None) -> bool:
    """A release, pedal or noise take (_release_worded) RELEASE_QUIET_DB or more under the
    notes of its own folder, or, in a "Pedal" or "Noise" folder (rules._pedal_noise_dir, with
    its library path `rel`), under the notes of the folders beside that one: the key's or
    damper's noise, however its name states a note. An organ's pedal notes and a synth's noise
    patches are as loud as the notes beside them, so they stay notes."""
    if not note_rms or not _release_worded(r.filename):
        return False
    here = os.path.dirname(r.path or "")
    ref, v = note_rms.get(here), getattr(r, "rms_mean", None)
    if not ref and rel:
        up = _pedal_noise_dir(rel)
        if up:
            folder = here
            for _ in range(up):
                folder = os.path.dirname(folder)
            inside = os.path.join(folder, os.path.relpath(here, folder).split(os.sep)[0])
            near = [x for k, x in note_rms.items()
                    if (k == folder or k.startswith(folder + os.sep))
                    and k != inside and not k.startswith(inside + os.sep)]
            ref = float(np.median(near)) if near else None
    return bool(ref and v is not None and (v <= 0 or 20.0 * np.log10(v / ref) <= -RELEASE_QUIET_DB))
